import torch
import numpy as np
from sklearn.metrics import confusion_matrix

class AccuracyEvaluator:
    
    def __init__(self, class_index_per_task):
        self.class_index_per_task = class_index_per_task
        self.num_tasks = len(class_index_per_task)


    def confusion_matrix(self, logits, targets, task_id, normalize=False, class_ids=None):
        class_conf_matrix = self._class_wise_confusion_matrix(
            logits, targets, task_id, normalize, class_ids=class_ids
        )
        task_conf_matrix = self._task_wise_confusion_matrix(
            logits, targets, task_id, normalize, class_ids=class_ids
        )

        return {'class_conf_matrix': class_conf_matrix,
                'task_conf_matrix': task_conf_matrix}


    @staticmethod
    def _as_numpy(value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
        return np.asarray(value)

    def _prediction_labels(self, logits, class_ids=None):
        logits = self._as_numpy(logits)
        pred_cols = np.argmax(logits, axis=1)
        if class_ids is None:
            return pred_cols
        class_ids = self._as_numpy(class_ids).reshape(-1)
        if logits.shape[1] != len(class_ids):
            raise ValueError(
                "class_ids must align with the logit columns: "
                f"got {len(class_ids)} ids for {logits.shape[1]} columns."
            )
        return class_ids[pred_cols]

    def calc_accuracy(self, logits, targets, task_id, class_ids=None):
        logits = logits.cpu().numpy()
        targets = targets.cpu().numpy()

        overall_right_cnt = self._count_right_pred_num(logits, targets, class_ids=class_ids)
        overall_acc_mean = overall_right_cnt / len(targets)

        seen_task_classes = self.class_index_per_task[:task_id + 1]
        task_accuracies = []
        for classes in seen_task_classes:
            task_sample_indices = np.where(np.isin(targets, classes))[0]
            if len(task_sample_indices) == 0:
                task_accuracies.append(0.0)
                continue

            task_sample_logits = logits[task_sample_indices]
            task_sample_targets = targets[task_sample_indices]
            task_right_cnt = self._count_right_pred_num(
                task_sample_logits, task_sample_targets, class_ids=class_ids
            )

            task_acc_mean = task_right_cnt / len(task_sample_indices)
            task_accuracies.append(round(100 * task_acc_mean, 2))

        base_avg_acc = task_accuracies[0]
        inc_avg_acc = sum(task_accuracies[1:]) / (len(task_accuracies) - 1) if len(task_accuracies) > 1 else 0.0
        harmonic_acc = 2 * base_avg_acc * inc_avg_acc / (base_avg_acc + inc_avg_acc) if inc_avg_acc > 0 else 0.0
        macro_task_acc = float(np.mean(task_accuracies)) if task_accuracies else 0.0
        return {'mean_acc': round(100 * overall_acc_mean, 2), 
                'task_acc': task_accuracies,
                'harmonic_acc': round(harmonic_acc, 2),
                'base_avg_acc': round(base_avg_acc, 2),
                'inc_avg_acc': round(inc_avg_acc, 2),
                'macro_task_acc': round(macro_task_acc, 2)}


    def _count_right_pred_num(self, logits, targets, class_ids=None):
        pred = self._prediction_labels(logits, class_ids=class_ids)
        return np.sum(pred == targets)

    def error_flow(self, logits, targets, task_id, class_ids=None):
        """Return interpretable base/old-novel/current-novel error flows.

        ``class_ids`` maps logit columns back to global labels.  It is optional
        for backwards compatibility with the repository's contiguous-label
        experiments, but required by any reordered PrototypeBank.
        """
        logits_np = self._as_numpy(logits)
        targets_np = self._as_numpy(targets).reshape(-1)
        preds_np = self._prediction_labels(logits_np, class_ids=class_ids)
        if targets_np.shape[0] != preds_np.shape[0]:
            raise ValueError("targets and logits must contain the same number of samples.")

        seen_tasks = self.class_index_per_task[:task_id + 1]
        target_tasks = self._determine_tasks(targets_np, seen_tasks)
        pred_tasks = self._determine_tasks(preds_np, seen_tasks)

        def group(task_values):
            result = np.full_like(task_values, 1)  # old novel by default
            result[task_values == 0] = 0
            result[task_values == task_id] = 2
            return result

        actual_groups = group(target_tasks)
        predicted_groups = group(pred_tasks)
        names = ("base", "old_novel", "current_novel")
        counts = np.zeros((3, 3), dtype=np.int64)
        for source in range(3):
            for target in range(3):
                counts[source, target] = int(
                    np.sum((actual_groups == source) & (predicted_groups == target))
                )

        rates = np.zeros_like(counts, dtype=np.float64)
        row_sums = counts.sum(axis=1, keepdims=True)
        np.divide(counts, row_sums, out=rates, where=row_sums > 0)
        named_rates = {
            f"{names[source]}->{names[target]}": float(rates[source, target])
            for source in range(3) for target in range(3)
        }
        return {
            "counts": counts,
            "rates": rates,
            "named_rates": named_rates,
            "labels": names,
        }


    def _determine_tasks(self, samples, task_classes):
        tasks = np.zeros_like(samples)
        for task_id, classes in enumerate(task_classes):
            class_mask = np.isin(samples, classes)
            tasks[class_mask] = task_id
        return tasks
    


    def _task_wise_confusion_matrix(self, logits, targets, task_id, normalize=False, class_ids=None):
        logits_np = logits.cpu().numpy()
        targets_np = targets.cpu().numpy()
        
        seen_task_classes = [cls for cls in self.class_index_per_task[:task_id + 1]]
        actual_tasks = self._determine_tasks(targets_np, seen_task_classes)
        predicted_tasks = self._determine_tasks(
            self._prediction_labels(logits_np, class_ids=class_ids), seen_task_classes
        )

        task_conf_matrix = confusion_matrix(actual_tasks, predicted_tasks, labels=range(len(seen_task_classes)))

        if normalize:
            task_conf_matrix = task_conf_matrix.astype('float')
            row_sums = task_conf_matrix.sum(axis=1, keepdims=True)
            task_conf_matrix /= row_sums

        return task_conf_matrix

    def _class_wise_confusion_matrix(self, logits, targets, task_id, normalize=False, class_ids=None):
        logits_np = logits.cpu().numpy()
        targets_np = targets.cpu().numpy()

        seen_classes = np.concatenate([cls for cls in self.class_index_per_task[:task_id + 1]])
        unique_seen_classes = np.unique(seen_classes)
        valid_indices = np.isin(targets_np, unique_seen_classes)
        valid_logits = logits_np[valid_indices]
        valid_targets = targets_np[valid_indices]

        if class_ids is None:
            preds = np.argmax(valid_logits, axis=1)
        else:
            preds = self._prediction_labels(valid_logits, class_ids=class_ids)
        conf_matrix = confusion_matrix(valid_targets, preds, labels=unique_seen_classes)

        if normalize:
            conf_matrix = conf_matrix.astype('float')
            row_sums = conf_matrix.sum(axis=1, keepdims=True)
            conf_matrix /= row_sums

        return conf_matrix


    def task_class_confusion_matrix(self, class_labels, true_task_labels, logits):
        """
        Compute the task-class confusion matrix.

        Args:
        - class_labels (torch.Tensor): Tensor of ground truth class labels for each sample.
        - true_task_labels (torch.Tensor): Tensor of ground truth task labels for each sample.
        - logits (torch.Tensor): The logits output from the model for each sample.
        
        Returns:
        - np.array: A confusion matrix of shape (num_classes, num_tasks)
        """
        if isinstance(class_labels, torch.Tensor):
            class_labels = class_labels.cpu().numpy()
        if isinstance(true_task_labels, torch.Tensor):
            true_task_labels = true_task_labels.cpu().numpy()
        if isinstance(logits, torch.Tensor):
            logits = logits.cpu().numpy()
        
        predicted_task_labels = np.argmax(logits, axis=1)
        
        unique_classes = np.unique(class_labels)
        unique_tasks = np.arange(10)
        
        confusion_mat = np.zeros((len(unique_classes), len(unique_tasks)))
        
        for i, cls in enumerate(unique_classes):
            for j, task in enumerate(unique_tasks):
                idx = np.where((class_labels == cls) & (predicted_task_labels == task))[0]
                task_correct = np.sum(predicted_task_labels[idx] == task)
                confusion_mat[i, j] = task_correct
        
        return confusion_mat


def report_fscil_goals(dataset, curve, final_base, *, version=11, paired_base=None):
    """Post-run comparisons only. Never feed the results back into training or scoring."""
    name = dataset.lower()
    # Sessions including Base, minimum final, reference S0, maximum PD, previous final Base.
    targets = {"cifar100": (9, 81.80, 90.80, 9., 88.45),
               "miniimagenet": (9, 92.37, 97.37, 5., 95.67),
               "cub200": (11, 77.65, None, None, 83.31)}
    if name not in targets or len(curve) != targets[name][0]:
        return
    _, minimum, initial, limit, reference = targets[name]
    if version == 13 and name == "cub200":
        # Preserve the current S0 and final Base as well as the v8 final, PD and AA.
        initial, limit, reference = 87.57, 9.71, 84.95
    if paired_base is not None:
        reference = max(reference, paired_base)
    pd = round(curve[0] - curve[-1], 8)
    missed = []
    if curve[-1] < minimum:
        missed.append("final")
    if initial is not None and curve[0] < initial:
        missed.append("S0")
    if limit is not None and pd > limit:
        missed.append("PD")
    if version == 13:
        if final_base < reference:
            missed.append("Base")
        if name == "cub200" and round(float(np.mean(curve)), 8) < 80.26:
            missed.append("AA")
    if version in (12, 13):
        # Archived complete runs, distinct from the paired same-encoder diagnostics.
        previous_final, previous_base, previous_pd = {
            "cifar100": (71.85, 86.98, 18.95),
            "miniimagenet": (90.30, 95.40, 7.07),
            "cub200": (77.24, 84.95, 10.33),
        }[name]
        print(f"=> [Archived-v11] dataset={dataset} final_delta_pp={curve[-1]-previous_final:+.2f} "
              f"base_delta_pp={final_base-previous_base:+.2f} pd_delta_pp={pd-previous_pd:+.2f}")
    print(f"=> [V{version}-Goals] dataset={dataset} S0={curve[0]:.2f} final={curve[-1]:.2f} "
          f"target_final={minimum:.2f} PD={pd:.2f} AA={np.mean(curve):.3f} "
          f"missed={','.join(missed) or 'none'} final_base={final_base:.2f} "
          f"base_delta_pp={final_base-reference:+.2f} base_regression={final_base < reference}")
