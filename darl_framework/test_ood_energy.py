import argparse
import os
import torch
import numpy as np
from tqdm import tqdm
import collections
from sklearn.metrics import roc_curve

from parse_config import ConfigParser
import model.models as module_arch
import utils.data_loader as module_dataloader
import pytorch_ood.detector as detector

from pytorch_ood.utils import OODMetrics
import pandas as pd
from utils.shot_groups import class_group_masks

# to prevent PIL error from reading large images:
# See https://github.com/eriklindernoren/PyTorch-YOLOv3/issues/162#issuecomment-491115265
# or https://stackoverflow.com/questions/12984426/pil-ioerror-image-file-truncated-with-big-images
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True 


def acc_at_ood_tpr(
    id_scores,
    ood_scores,
    id_correct,
    id_targets,
    shot_masks,
    tpr_level=0.95,
):
    """Compute EAT's ACC@TPR metric (ACC95 when ``tpr_level=0.95``).

    Larger detector scores are assumed to indicate OOD. The ROC threshold
    closest to the requested OOD true-positive rate is selected, matching the
    official EAT evaluation. ID samples at or below that threshold are retained
    for classification.
    """
    id_scores = np.asarray(id_scores).reshape(-1)
    ood_scores = np.asarray(ood_scores).reshape(-1)
    id_correct = np.asarray(id_correct, dtype=bool).reshape(-1)
    id_targets = np.asarray(id_targets, dtype=np.int64).reshape(-1)

    all_scores = np.concatenate([ood_scores, id_scores], axis=0)
    is_ood = np.concatenate(
        [
            np.ones(ood_scores.shape[0], dtype=np.int64),
            np.zeros(id_scores.shape[0], dtype=np.int64),
        ],
        axis=0,
    )
    fpr, tpr, thresholds = roc_curve(is_ood, all_scores)
    cutoff = int(np.argmin(np.abs(tpr - float(tpr_level))))
    threshold = float(thresholds[cutoff])
    kept = id_scores <= threshold

    def retained_accuracy():
        if not np.any(kept):
            return float("nan")
        return float(np.mean(id_correct[kept]))

    def retained_group_accuracy(class_mask):
        """Macro-average retained accuracy over classes in one shot group."""
        per_class = []
        for class_index in np.flatnonzero(np.asarray(class_mask, dtype=bool)):
            selected = kept & (id_targets == class_index)
            if np.any(selected):
                per_class.append(float(np.mean(id_correct[selected])))
        return float(np.mean(per_class)) if per_class else float("nan")

    many_mask, medium_mask, few_mask = shot_masks
    return {
        "threshold": threshold,
        "ood_tpr": float(tpr[cutoff]),
        "id_rejection_rate": float(fpr[cutoff]),
        "id_coverage": float(np.mean(kept)),
        "overall": retained_accuracy(),
        "many": retained_group_accuracy(many_mask),
        "medium": retained_group_accuracy(medium_mask),
        "few": retained_group_accuracy(few_mask),
        "kept_count": int(np.sum(kept)),
        "id_count": int(kept.size),
    }


class EvalModel:
    def __init__(self, config) -> None:
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.num_classes = config["arch"]["args"]["num_classes"]
        self.logger = config.get_logger('test')
        self.ood_image_count = 0
        self.primary_ood_detector = str(
            config.config.get("test_ood_detector", "energy")
        ).lower()
        trainer_args = config.config.get("trainer", {}).get("args", {})
        self.energy_temperature = float(
            config.config.get(
                "test_energy_temperature",
                trainer_args.get("ood_temperature", 1.0),
            )
        )
        self.odin_eps = float(config.config.get("test_odin_eps", 0.05))
        self.odin_temperature = float(
            config.config.get("test_odin_temperature", 1000.0)
        )

        # setup data_loader instances
        self.train_data_loader = config.init_obj(
            'data_loader',
            module_dataloader,
            allow_override=True,
            training=True
        )
        self.val_data_loader = config.init_obj(
            'data_loader',
            module_dataloader,
            allow_override=True,
            training=False,
            shuffle=False
        )
        self.ood_data_loader = config.init_obj(
            'ood_data_loader', 
            module_dataloader,
            allow_override = True, 
            split = "train" if config["ood_data_loader"]["args"]["ood_data"] == "Imagenet-Extra" else "val", 
            image_size = (224, 224) if config["dataset"] == "imagenet" else(32, 32)
        )

        # build model
        self.model = self.get_model(returns_feat = True)

        # ood_detectors
        self.build_ood_detectors()
        # ODIN and MCD need the predict(data) path. Energy/MaxLogit use logits
        # through predict_features(output), so they stay outside this list.
        self.ood_without_fit = ["Logit_ODIN", "Prob_MCD"]

        # metrics
        self.ood_metrics = OODMetrics(device=self.device)

        self.get_experiment_info()
        self.initialize()
    
    def initialize(self):
        self.ood_score = []
        self.ood_target = []
        self.real_target = []
        self.id_ood_score = []
        self.id_correct_comp = []
        self.id_correct_raw = []
        self.ood_metrics.reset()
        self.confusion_matrix = torch.zeros(
            self.num_classes, self.num_classes, device=self.device
        )
        self.raw_confusion_matrix = torch.zeros(
            self.num_classes, self.num_classes, device=self.device
        )

    def get_model(self, returns_feat):
        model = self.config.init_obj('arch', module_arch, allow_override=True, returns_feat=returns_feat) 
        checkpoint = torch.load(self.config.resume, map_location="cpu", weights_only=False)
        state_dict = checkpoint['state_dict']
        if self.config['n_gpu'] > 1:
            model = torch.nn.DataParallel(model)
        model.load_state_dict(state_dict)
        model = model.to(self.device)
        model.eval()
        return model

    @torch.no_grad()
    def val(self):
        # Use every detector to evaluate the OOD
        for detector_name, detector in self.ood_detectors.items():
            # reset the detector
            self.current_detector_name = detector_name
            self.current_detector = detector

            # These are for the detectors that need fitting
            if self.current_detector_name not in self.ood_without_fit:
                if hasattr(self.current_detector, "fit"):
                    print(f"Fitting {self.current_detector_name}")
                    self.current_detector.fit(self.train_data_loader, device=self.device)

            # val of OOD set
            self._val_ood()

            # val of test set (balanced set)
            self._val(mode="val")

            # compute metrics
            self.compute_metrics()

            # reset the evaluation
            self.initialize()

    @torch.no_grad()
    def _val(self, mode=None):
        """
        Evaluate the model on the validation set (ID set)
        """
        self.ood_metrics.reset()  # reset the metrics
        for data, target in tqdm(self.val_data_loader, desc=f"ID:{mode} set"):
            data, target = data.to(self.device), target.to(self.device)

            # Classification output for ID accuracy / shot-wise accuracy
            outputs = self.model(data)
            if isinstance(outputs, dict):
                classification_output = outputs.get("output_comp", outputs["output"])
                energy_output = outputs.get("output_energy", outputs["output"])
            else:
                classification_output = outputs
                energy_output = outputs

            if self.current_detector_name in self.ood_without_fit:  # without fitting
                ood_score = self.current_detector.predict(data)
            else:  # need fitting
                # OOD score
                if self.current_detector_name[:4] == "Feat":  # use feature
                    feat_for_ood = outputs["feat"][-1] if isinstance(outputs, dict) else energy_output
                    ood_score = self.current_detector.predict_features(feat_for_ood)
                else:  # use logits
                    ood_score = self.current_detector.predict_features(energy_output)

            self.ood_score.append(ood_score)
            self.ood_target.append(torch.ones_like(ood_score))
            self.real_target.append(target)
            self.id_ood_score.append(ood_score.detach().cpu())
            self.id_correct_comp.append(
                classification_output.argmax(dim=1).eq(target).detach().cpu()
            )
            self.id_correct_raw.append(
                energy_output.argmax(dim=1).eq(target).detach().cpu()
            )

            # Update confusion matrix for ID classification metrics
            for t, p_comp, p_raw in zip(
                target.view(-1),
                classification_output.argmax(dim=1).view(-1),
                energy_output.argmax(dim=1).view(-1),
            ):
                self.confusion_matrix[t.long(), p_comp.long()] += 1
                self.raw_confusion_matrix[t.long(), p_raw.long()] += 1

    def _val_ood(self):
        for data in tqdm(self.ood_data_loader, desc=f"[{self.current_detector_name}] OOD detecting"):
            # preprocess the data
            if isinstance(data, dict):
                data = data["img"]
            if isinstance(data, list):
                data = data[0]
            if isinstance(data, tuple):
                data = data[0]
                data = data.unsqueeze(0)
            data = data.to(self.device)

            if self.current_detector_name in self.ood_without_fit:
                ood_score = self.current_detector.predict(data)
            else:
                outputs = self.model(data)
                energy_output = outputs.get("output_energy", outputs["output"])
                
                # OOD score
                if self.current_detector_name[:4] == "Feat":
                    ood_score = self.current_detector.predict_features(outputs["feat"][-1])
                else:
                    ood_score = self.current_detector.predict_features(energy_output)
            
            self.ood_score.append(ood_score)
            self.ood_target.append(-1 * torch.ones_like(ood_score))
            self.real_target.append(-1 * torch.ones_like(ood_score))
            

    def build_ood_detectors(self):
        model = self.get_model(returns_feat=False)
        model.eval()
        self.ood_detectors = {}

        if self.primary_ood_detector in {"energy", "all"}:
            self.ood_detectors["Logit_Energy"] = detector.EnergyBased(
                model,
                t=self.energy_temperature,
            )

        if self.primary_ood_detector in {"maxlogit", "all"}:
            self.ood_detectors["Logit_MaxLogit"] = detector.MaxLogit(model)

        if self.primary_ood_detector in {"odin", "all"}:
            odin_model = self.get_model(returns_feat=False)
            # ODIN needs input gradients, but the classifier itself must remain
            # in evaluation mode so BatchNorm statistics are not updated by the
            # ID/OOD evaluation batches.
            odin_model.eval()
            self.ood_detectors["Logit_ODIN"] = detector.ODIN(
                odin_model,
                eps=self.odin_eps,
                temperature=self.odin_temperature,
            )

        if len(self.ood_detectors) == 0:
            raise ValueError(
                "Unsupported --ood_detector '{}'. Use energy, maxlogit, odin, or all.".format(
                    self.primary_ood_detector
                )
            )


    def get_experiment_info(self):
        self.train_cls_num_list = np.array(self.train_data_loader.cls_num_list)
        self.many_shot, self.medium_shot, self.few_shot = class_group_masks(
            self.train_cls_num_list
        )

        num_params = sum(p.numel() for p in self.model.parameters())
        self.logger.info("Summary of Evaluation")
        self.logger.info(f"In Distribution Dataset: {self.config['data_loader']['args']['data_dir']}")
        self.logger.info(f"Many Shot Training Image Count: {self.train_cls_num_list[self.many_shot].sum()}")
        self.logger.info(f"Medium Shot Training Image Count: {self.train_cls_num_list[self.medium_shot].sum()}")
        self.logger.info(f"Few Shot Training Image Count: {self.train_cls_num_list[self.few_shot].sum()}")
        self.logger.info(f"Out of Distribution Dataset: {self.config['ood_data_loader']['args']['ood_data']}")
        self.logger.info(f"Out of Distribution Data Dir: {self.config['ood_data_loader']['args'].get('data_dir', '')}")
        self.logger.info(f"Primary OOD Score: {self.primary_ood_detector}")
        self.logger.info(f"Energy Temperature: {self.energy_temperature}")
        self.logger.info(f"ODIN Epsilon: {self.odin_eps}")
        self.logger.info(f"ODIN Temperature: {self.odin_temperature}")
        self.logger.info(f"Model: {self.config['arch']['type']}")
        self.logger.info(f"Total parameters for Model: {num_params}")


    def compute_metrics(self):
        # initiate the log
        log = {
            "name": self.config.whole_name, 
            "ood_detector": self.current_detector_name,
            "ood_dataset": self.config['ood_data_loader']['args']['ood_data'],
            "ood_data_dir": self.config["ood_data_loader"]["args"].get("data_dir", ""),
            "primary_ood_score": self.primary_ood_detector,
            "energy_temperature": self.energy_temperature,
            "odin_eps": self.odin_eps,
            "odin_temperature": self.odin_temperature,
        }
        # concatenate the target & score
        ood_score = torch.cat(self.ood_score, dim=0)
        ood_target = torch.cat(self.ood_target, dim=0).long()
        real_target = torch.cat(self.real_target, dim=0).cpu().int().numpy()

        # Calcualte metrics: overall
        self.ood_metrics.update(ood_score, ood_target)
        ood_metrics = self.ood_metrics.compute()
        for name, val in ood_metrics.items():
            log[name] = round(val, 4)*100

        # Calculate metrics: many, medium, and few shot
        for shot_type, mask in zip(
                ["many_shot", "medium_shot", "few_shot"],
                [self.many_shot, self.medium_shot, self.few_shot]
            ):
            self.ood_metrics.reset()
            shot_mask = mask[real_target] | (ood_target.cpu().numpy() == -1)
            self.ood_metrics.update(ood_score[shot_mask], ood_target[shot_mask])
            shot_metrics = self.ood_metrics.compute()
            for name, val in shot_metrics.items():
                log[f"{shot_type}_{name}"] = round(val, 4)*100

        # Classification metrics on ID validation set (including tail classes)
        acc_per_class = self.confusion_matrix.diag() / self.confusion_matrix.sum(1).clamp_min(1)
        acc = acc_per_class.detach().cpu().numpy()

        id_accuracy = (self.confusion_matrix.diag().sum() / self.confusion_matrix.sum().clamp_min(1)).item()
        id_many_shot_acc = float(np.nanmean(acc[self.many_shot])) if np.any(self.many_shot) else float("nan")
        id_medium_shot_acc = float(np.nanmean(acc[self.medium_shot])) if np.any(self.medium_shot) else float("nan")
        id_few_shot_acc = float(np.nanmean(acc[self.few_shot])) if np.any(self.few_shot) else float("nan")

        raw_acc_per_class = (
            self.raw_confusion_matrix.diag()
            / self.raw_confusion_matrix.sum(1).clamp_min(1)
        )
        raw_acc = raw_acc_per_class.detach().cpu().numpy()
        raw_id_accuracy = (
            self.raw_confusion_matrix.diag().sum()
            / self.raw_confusion_matrix.sum().clamp_min(1)
        ).item()
        raw_many_shot_acc = float(np.nanmean(raw_acc[self.many_shot])) if np.any(self.many_shot) else float("nan")
        raw_medium_shot_acc = float(np.nanmean(raw_acc[self.medium_shot])) if np.any(self.medium_shot) else float("nan")
        raw_few_shot_acc = float(np.nanmean(raw_acc[self.few_shot])) if np.any(self.few_shot) else float("nan")

        # EAT's ACC@FPR_n: reject the n fraction of ID samples with the
        # largest OOD scores, then compute classification accuracy on the
        # remaining ID samples. EnergyBased returns larger scores for samples
        # that look more OOD, so descending order is the rejection order.
        id_scores = torch.cat(self.id_ood_score, dim=0)
        id_correct_comp = torch.cat(self.id_correct_comp, dim=0)
        id_correct_raw = torch.cat(self.id_correct_raw, dim=0)
        reject_order = torch.argsort(id_scores, descending=True, stable=True)

        def acc_at_fpr(correct, rate):
            reject_count = int(round(float(rate) * int(correct.numel())))
            reject_count = min(max(reject_count, 0), max(int(correct.numel()) - 1, 0))
            kept_indices = reject_order[reject_count:]
            return float(correct[kept_indices].float().mean().item())

        acc_fpr_rates = (0.0, 0.001, 0.01, 0.1)
        acc_fpr_comp = {
            f"ACC@FPR{rate:g}": round(acc_at_fpr(id_correct_comp, rate), 4) * 100
            for rate in acc_fpr_rates
        }
        acc_fpr_raw = {
            f"raw_ACC@FPR{rate:g}": round(acc_at_fpr(id_correct_raw, rate), 4) * 100
            for rate in acc_fpr_rates
        }
        id_mask = ood_target.cpu().numpy() == 1
        id_targets = real_target[id_mask]
        acc95_comp = acc_at_ood_tpr(
            id_scores.numpy(),
            ood_score[ood_target == -1].detach().cpu().numpy(),
            id_correct_comp.numpy(),
            id_targets,
            (self.many_shot, self.medium_shot, self.few_shot),
        )
        acc95_raw = acc_at_ood_tpr(
            id_scores.numpy(),
            ood_score[ood_target == -1].detach().cpu().numpy(),
            id_correct_raw.numpy(),
            id_targets,
            (self.many_shot, self.medium_shot, self.few_shot),
        )

        log.update({
            "id_accuracy": round(id_accuracy, 4) * 100,
            "id_comp_accuracy": round(id_accuracy, 4) * 100,
            "id_many_shot_acc": round(id_many_shot_acc, 4) * 100,
            "id_medium_shot_acc": round(id_medium_shot_acc, 4) * 100,
            "id_few_shot_acc": round(id_few_shot_acc, 4) * 100,
            "id_comp_many_shot_acc": round(id_many_shot_acc, 4) * 100,
            "id_comp_medium_shot_acc": round(id_medium_shot_acc, 4) * 100,
            "id_comp_few_shot_acc": round(id_few_shot_acc, 4) * 100,
            "id_raw_accuracy": round(raw_id_accuracy, 4) * 100,
            "id_raw_many_shot_acc": round(raw_many_shot_acc, 4) * 100,
            "id_raw_medium_shot_acc": round(raw_medium_shot_acc, 4) * 100,
            "id_raw_few_shot_acc": round(raw_few_shot_acc, 4) * 100,
            "ACC95": round(acc95_comp["overall"], 4) * 100,
            "ACC95_many": round(acc95_comp["many"], 4) * 100,
            "ACC95_medium": round(acc95_comp["medium"], 4) * 100,
            "ACC95_few": round(acc95_comp["few"], 4) * 100,
            "ACC95_ID_coverage": round(acc95_comp["id_coverage"], 4) * 100,
            "ACC95_ID_rejection": round(acc95_comp["id_rejection_rate"], 4) * 100,
            "ACC95_OOD_TPR": round(acc95_comp["ood_tpr"], 4) * 100,
            "ACC95_threshold": acc95_comp["threshold"],
            "ACC95_ID_kept": acc95_comp["kept_count"],
            "ACC95_ID_total": acc95_comp["id_count"],
            "raw_ACC95": round(acc95_raw["overall"], 4) * 100,
            "raw_ACC95_many": round(acc95_raw["many"], 4) * 100,
            "raw_ACC95_medium": round(acc95_raw["medium"], 4) * 100,
            "raw_ACC95_few": round(acc95_raw["few"], 4) * 100,
            **acc_fpr_comp,
            **acc_fpr_raw,
        })

        # Log the metrics
        for key, value in log.items():
            if isinstance(value, str):
                self.logger.info('    {:15s}: {}'.format(str(key), value))
            else:
                self.logger.info('    {:15s}: {:0.2f}'.format(str(key), value))

        # ==== Save the metrics ====
        # 将 log 字典转换为 DataFrame，这里每个 log 对应一行
        df = pd.DataFrame([log])
        log_path = str(self.config._save_dir) + '/log.xlsx'
 
        if not os.path.exists(log_path):
            # 如果文件不存在，直接保存（会自动生成表头）
            df.to_excel(log_path, index=False)
        else:
            # 文件存在，使用 ExcelWriter 追加数据
            with pd.ExcelWriter(log_path, mode='a', engine='openpyxl', if_sheet_exists='overlay') as writer:
                sheet_name = writer.book.sheetnames[0]  # 获取当前工作表名称，默认一般是 "Sheet1"
                startrow = writer.book[sheet_name].max_row  # 计算当前表已有的行数
                df.to_excel(writer, index=False, header=False, startrow=startrow)  # 追加写入数据，不写入表头


if __name__ == '__main__':
    # These won't be recorded in config
    args = argparse.ArgumentParser(description='PyTorch Template')
    args.add_argument('-c', '--config', default=None, type=str,
                      help='config file path (default: None)')
    args.add_argument('-r', '--resume', default=None, type=str,
                      help='path to latest checkpoint (default: None)')
    args.add_argument('-d', '--device', default=None, type=str,
                      help='indices of GPUs to enable (default: all)')
    args.add_argument('-id', '--run_id', default=None, type=str,
                    help='run_id, use this to make experimental folder \
                    determinstic for running .sh (default: None)')
    args.add_argument('-o', '--ood', default=False, type=bool,
                      help='Evaluate OoD (default: True)')

    # These will change the config
    CustomArgs = collections.namedtuple('CustomArgs', 'flags type target')
    options = [
        CustomArgs(['--test_ood'], type=str, target='test_ood'),
        CustomArgs(['--ood_data'], type=str, target='ood_data_loader;args;ood_data'),
        CustomArgs(['--ood_data_dir'], type=str, target='ood_data_loader;args;data_dir'),
        CustomArgs(['--train_txt_dir'], type=str, target='ood_data_loader;args;train_dir'),
        CustomArgs(['--test_txt_dir'], type=str, target='ood_data_loader;args;val_dir'),
        CustomArgs(['--ood_detector'], type=str, target='test_ood_detector'),
        CustomArgs(['--energy_temperature'], type=float, target='test_energy_temperature'),
        CustomArgs(['--odin_eps'], type=float, target='test_odin_eps'),
        CustomArgs(['--odin_temperature'], type=float, target='test_odin_temperature')
    ]
    
    config = ConfigParser.from_args(args, options, train=False)

    # test all the OOD datasets
    if config["ood_data_loader"]["args"]["ood_data"] == "all":
        # OOD = others
        ood_datasets = ["SVHN", "DTD", "TinyImageNet", "places365", "LSUNCrop", "LSUNResize"]
        for ood_data in ood_datasets:
            config["ood_data_loader"]["args"]["ood_data"] = ood_data
            config["ood_data_loader"]["args"]["data_dir"] = f"data/LTOOD/OOD/{ood_data}"
            evaluation = EvalModel(config)
            evaluation.val()
        # OOD = iNaturalist2018 (validation set)
        config["ood_data_loader"]["args"]["ood_data"] = "iNaturalist2018"
        config["ood_data_loader"]["args"]["data_dir"] = "data/LTOOD/iNaturalist2018"
        evaluation = EvalModel(config)
        evaluation.val()
    
    # test a single OOD dataset
    else:
        evaluation = EvalModel(config)
        evaluation.val()
