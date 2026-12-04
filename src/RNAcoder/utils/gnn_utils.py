import os

import copy
import inspect
import json
import random
import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter
import wandb


class RNATrainer:
    # Priority order for the early-stopping monitor metric, matching the
    # priority used to pick the best epoch post-hoc in
    # gnn_eval._best_val_metrics: val_auc > val_balanced_accuracy > val_mcc,
    # falling back to val_loss (minimized) if none of those are present.
    _MONITOR_PRIORITY = ("val_balanced_accuracy", "val_auc", "val_mcc")

    def __init__(self, task, model, rep="pyg", wandb_project="", wandb_entity=None, exp_name="default",
                 learning_rate=0.001, weight_decay=0.0, epochs=100, seed=0, batch_size=8, output="wandb", log_dir="runs/",
                 loss_weights="sqrt_ratio", additional_hyperparameters={}, save_detailed_metrics=False,
                 early_stopping_patience=30, train_eval_interval=20, model_selection="best_val",
                 log_test_metrics=True, use_cosine_annealing=False, cosine_warm_restarts_kwargs=None,
                 plateau_scheduler_kwargs=None, selection_monitor=None, early_stopping_monitor=None):
        self.task = task
        self.representation = rep
        self.model = model
        self.wandb_project = wandb_project
        # None lets wandb fall back to the WANDB_ENTITY env var or the
        # caller's default entity, same convention as train.py's --wandb_entity.
        self.wandb_entity = wandb_entity
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.exp_name = exp_name
        self.training_log = []
        self.seed = seed
        self.batch_size = batch_size
        self.output = output
        self.log_dir = log_dir
        self.loss_weights = loss_weights
        self.additional_hyperparameters = additional_hyperparameters
        self.save_detailed_metrics = save_detailed_metrics
        # Stop once val hasn't improved for this many epochs (None disables).
        self.early_stopping_patience = early_stopping_patience
        # Full train-split evaluation (an extra forward pass over the whole
        # train set) only runs every `train_eval_interval` epochs, matching
        # the epoch at which it's actually printed — val is still evaluated
        # every epoch since it drives early stopping.
        self.train_eval_interval = train_eval_interval
        # Model-selection strategy:
        #   "best_val"   — early-stop on the monitored val metric and restore
        #                  the best-val weights before the final test eval
        #                  (results describe the val-selected model).
        #   "last_epoch" — ignore early stopping, run the full `epochs`, and
        #                  keep the last-epoch weights (results describe the
        #                  final iterate). Aggregation reports the last epoch's
        #                  val metrics rather than the best-val ones.
        self.model_selection = model_selection
        # When True, the full test-split metrics are evaluated and logged every
        # epoch (like val), on top of the single final test evaluation in
        # save_results(). Purely for monitoring; does not affect model selection
        # or early stopping (those remain driven by the val metrics only).
        self.log_test_metrics = log_test_metrics
        # When True, the optimizer's learning rate follows a cosine annealing
        # schedule over the run (torch.optim.lr_scheduler.CosineAnnealingLR
        # with T_max=self.epochs), stepped once per epoch. When False, the
        # learning rate stays constant at self.learning_rate.
        self.use_cosine_annealing = use_cosine_annealing
        # When set (a dict of T_0/T_mult/eta_min), overrides use_cosine_annealing
        # with torch.optim.lr_scheduler.CosineAnnealingWarmRestarts instead of
        # the plain single-decay CosineAnnealingLR.
        self.cosine_warm_restarts_kwargs = cosine_warm_restarts_kwargs
        # When set (a dict of factor/patience/min_lr), overrides both cosine options with
        # torch.optim.lr_scheduler.ReduceLROnPlateau stepped on the val loss once per epoch
        # (plateau fine-tuning schedule).
        self.plateau_scheduler_kwargs = plateau_scheduler_kwargs
        # Metric keys of the per-epoch log (e.g. "val_global_balanced_accuracy") driving,
        # respectively, best-val weight selection and early stopping; maximized unless they
        # end in "loss". None keeps _monitor_value's _MONITOR_PRIORITY for that role. They
        # can differ (e.g. checkpoint on val balanced accuracy, early stopping on val AUC,
        # both pooled over residues).
        self.selection_monitor = selection_monitor
        self.early_stopping_monitor = early_stopping_monitor

    def setup(self):
        """Initialize wandb and model training"""
        if self.output == "tensorboard":
            self.train_writer = SummaryWriter(log_dir=self.log_dir+self.task.name+"/"+self.exp_name+"/train")
            self.val_writer = SummaryWriter(log_dir=self.log_dir+self.task.name+"/"+self.exp_name+"/val")
            if self.log_test_metrics:
                self.test_writer = SummaryWriter(log_dir=self.log_dir+self.task.name+"/"+self.exp_name+"/test")
        else:
            wandb.init(
                entity=self.wandb_entity,
                project=self.wandb_project,
                name=self.exp_name,
            )
        # Set seeds for reproducibility
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.manual_seed(self.seed)  # CPU random number generator
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)  # GPU random number generator for all GPUs

        # For additional control, especially with PyTorch's cudnn backend:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        # index_add_ (used by RelationalGraphConv's per-relation aggregation)
        # and a few other ops are nondeterministic on CUDA unless this is set;
        # warn_only=True prints a warning instead of raising for the rare op
        # with no deterministic kernel, rather than crashing the whole run.
        torch.use_deterministic_algorithms(True, warn_only=True)

        # rnaglib's GVPModel.configure_training(learning_rate) has no weight_decay
        # parameter (unlike RNAcoder's own PygModel), so only pass it through when
        # the model actually accepts it -- otherwise a GVP run would TypeError here
        # even at the default weight_decay=0.0.
        if "weight_decay" in inspect.signature(self.model.configure_training).parameters:
            self.model.configure_training(learning_rate=self.learning_rate, weight_decay=self.weight_decay)
        else:
            if self.weight_decay:
                print(
                    f"[RNATrainer] {type(self.model).__name__}.configure_training has no "
                    f"weight_decay parameter -- requested weight_decay={self.weight_decay} is ignored."
                )
            self.model.configure_training(learning_rate=self.learning_rate)

        if self.plateau_scheduler_kwargs is not None:
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.model.optimizer, mode="min", **self.plateau_scheduler_kwargs
            )
        elif self.cosine_warm_restarts_kwargs is not None:
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                self.model.optimizer, **self.cosine_warm_restarts_kwargs
            )
        elif self.use_cosine_annealing:
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.model.optimizer, T_max=self.epochs)
        else:
            self.scheduler = None

        self.task.add_representation(self.representation)

        self.task.get_split_loaders(recompute=False,
                                    batch_size=self.batch_size)

    def _monitor_value(self, metrics: dict, key: str | None = None) -> tuple[float, bool]:
        """Return (value, maximize) for the early-stopping monitor metric (*key* when given)."""
        if key is not None:
            return metrics[key], not key.endswith("loss")
        for key in self._MONITOR_PRIORITY:
            if key in metrics:
                return metrics[key], True
        return metrics["val_loss"], False

    def train(self):
        """Run training loop with logging"""
        self.setup()

        if self.model.num_classes == 2:
            neg_count = float(self.task.metadata["class_distribution"]["0"])
            pos_count = float(self.task.metadata["class_distribution"]["1"])
            if self.loss_weights=="sqrt_ratio":
                pos_weight = torch.tensor(np.sqrt(neg_count /
                                                    pos_count)).to(self.model.device,
                                                                    dtype=torch.float32)
            else:
                pos_weight = torch.tensor(neg_count/pos_count).to(self.model.device,dtype=torch.float32)
            self.model.criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        best_monitor = None
        best_epoch = None
        best_es_monitor = None
        epochs_no_improve = 0
        # Weights at the best-val epoch. Test is only evaluated once, in
        # save_results(), so to report the test metrics of the val-selected
        # model (rather than the last, post-overfitting iterate) we snapshot
        # the state dict here and restore it before that final evaluation.
        best_state = None

        for epoch in range(self.epochs):
            # Training phase
            self.model.train()
            for batch in self.task.train_dataloader:
                graph = batch[self.representation.name].to(self.model.device)
                self.model.optimizer.zero_grad()
                out = self.model(graph)
                loss = self.model.compute_loss(out, graph.y)
                loss.backward()
                self.model.optimizer.step()
            if self.scheduler is not None and self.plateau_scheduler_kwargs is None:
                self.scheduler.step()

            # Evaluation phase. Val is evaluated every epoch (it drives early
            # stopping); the full train-split evaluation is a redundant extra
            # forward pass over the whole train set, so it only runs on the
            # same cadence it's actually printed on, plus the final epoch.
            compute_train_metrics = (epoch % self.train_eval_interval == 0) or (epoch == self.epochs - 1)
            val_metrics = self.model.evaluate(self.task, split="val")
            train_metrics = self.model.evaluate(self.task, split="train") if compute_train_metrics else None
            # Optional per-epoch test-split evaluation, purely for monitoring
            # (does not influence early stopping or model selection).
            test_metrics = self.model.evaluate(self.task, split="test") if self.log_test_metrics else None

            # Log to wandb or Tensorboard
            metrics = {"epoch": epoch, **{f"val_{k}": v for k, v in val_metrics.items()}}
            if compute_train_metrics:
                metrics.update({f"train_{k}": v for k, v in train_metrics.items()})
            if self.log_test_metrics:
                metrics.update({f"test_{k}": v for k, v in test_metrics.items()})
            if self.output == "tensorboard":
                self.val_writer.add_scalar("Loss", val_metrics['loss'], epoch)
                if compute_train_metrics:
                    self.train_writer.add_scalar("Loss", train_metrics['loss'], epoch)
                if self.log_test_metrics:
                    self.test_writer.add_scalar("Loss", test_metrics['loss'], epoch)
            try:
                metrics["val_auc"] = val_metrics['auc']
                if compute_train_metrics:
                    metrics["train_auc"] = train_metrics['auc']
                if self.log_test_metrics:
                    metrics["test_auc"] = test_metrics['auc']
                if self.output == "tensorboard":
                    self.val_writer.add_scalar("AUC", val_metrics['auc'], epoch)
                    if compute_train_metrics:
                        self.train_writer.add_scalar("AUC", train_metrics['auc'], epoch)
                    if self.log_test_metrics:
                        self.test_writer.add_scalar("AUC", test_metrics['auc'], epoch)
            except:
                pass
            if self.task.metadata['multi_label']:
                metrics["val_jaccard"] = val_metrics["jaccard"]
                if compute_train_metrics:
                    metrics["train_jaccard"] = train_metrics["jaccard"]
                if self.log_test_metrics:
                    metrics["test_jaccard"] = test_metrics["jaccard"]
                if self.output == "tensorboard":
                    self.val_writer.add_scalar("Jaccard", val_metrics['jaccard'], epoch)
                    if compute_train_metrics:
                        self.train_writer.add_scalar("Jaccard", train_metrics['jaccard'], epoch)
                    if self.log_test_metrics:
                        self.test_writer.add_scalar("Jaccard", test_metrics['jaccard'], epoch)
            else:
                try:
                    metrics["val_balanced_accuracy"] = val_metrics["balanced_accuracy"]
                    if compute_train_metrics:
                        metrics["train_balanced_accuracy"] = train_metrics["balanced_accuracy"]
                    if self.log_test_metrics:
                        metrics["test_balanced_accuracy"] = test_metrics["balanced_accuracy"]
                    if self.output == "tensorboard":
                        self.val_writer.add_scalar("Balanced_acc", val_metrics['balanced_accuracy'], epoch)
                        if compute_train_metrics:
                            self.train_writer.add_scalar("Balanced_acc", train_metrics['balanced_accuracy'], epoch)
                        if self.log_test_metrics:
                            self.test_writer.add_scalar("Balanced_acc", test_metrics['balanced_accuracy'], epoch)
                except:
                    pass
                try:
                    metrics["val_mcc"] = val_metrics["mcc"]
                    if compute_train_metrics:
                        metrics["train_mcc"] = train_metrics["mcc"]
                    if self.log_test_metrics:
                        metrics["test_mcc"] = test_metrics["mcc"]
                    if self.output == "tensorboard":
                        self.val_writer.add_scalar("MCC", val_metrics['mcc'], epoch)
                        if compute_train_metrics:
                            self.train_writer.add_scalar("MCC", train_metrics['mcc'], epoch)
                        if self.log_test_metrics:
                            self.test_writer.add_scalar("MCC", test_metrics['mcc'], epoch)
                except:
                    pass
            if self.output == "wandb":
                wandb.log(metrics)
            self.training_log.append(metrics)

            if self.plateau_scheduler_kwargs is not None:
                self.scheduler.step(val_metrics["loss"])

            # Early stopping: track the monitored val metric (see _monitor_value).
            monitor_value, maximize = self._monitor_value(metrics, self.selection_monitor)
            improved = (
                best_monitor is None
                or (maximize and monitor_value > best_monitor)
                or (not maximize and monitor_value < best_monitor)
            )
            if improved:
                best_monitor = monitor_value
                best_epoch = epoch
                best_state = copy.deepcopy(self.model.state_dict())
            if self.early_stopping_monitor is None:
                epochs_no_improve = 0 if improved else epochs_no_improve + 1
            else:
                # Separate early-stopping metric (see __init__): its own best and patience counter.
                es_value, es_maximize = self._monitor_value(metrics, self.early_stopping_monitor)
                if (
                    best_es_monitor is None
                    or (es_maximize and es_value > best_es_monitor)
                    or (not es_maximize and es_value < best_es_monitor)
                ):
                    best_es_monitor = es_value
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1

            self._save_partial_results(
                last_epoch=epoch, selected_epoch=best_epoch if self.model_selection == "best_val" else epoch,
            )

            # Print progress
            if not epoch % self.train_eval_interval:
                print(
                    f"Epoch {epoch + 1}, "
                    f"Train Loss: {train_metrics['loss']:.4f}, Val Loss: {val_metrics['loss']:.4f}, "
                    f"Train Acc: {train_metrics['accuracy']:.4f}, Val Acc: {val_metrics['accuracy']:.4f}",
                )

            # Early stopping only applies to the "best_val" strategy; in
            # "last_epoch" mode we always run the full `epochs`.
            if (
                self.model_selection == "best_val"
                and self.early_stopping_patience is not None
                and epochs_no_improve >= self.early_stopping_patience
            ):
                print(
                    f"[EarlyStopping] no improvement in monitored val metric for "
                    f"{self.early_stopping_patience} epochs — stopping at epoch {epoch + 1}"
                )
                break

        # In "best_val" mode, restore the best-val weights so the test metrics
        # computed in save_results() describe the val-selected model, consistent
        # with the best-val metrics reported by gnn_eval._best_val_metrics
        # (rather than the last, post-overfitting iterate). In "last_epoch" mode
        # the weights are left at the final iterate on purpose.
        if self.model_selection == "best_val" and best_state is not None:
            self.model.load_state_dict(best_state)

        self.save_results()
        if self.output == "tensorboard":
            self.train_writer.flush()
            self.val_writer.flush()
            if self.log_test_metrics:
                self.test_writer.flush()
        else:
            wandb.finish()

    def _detailed_metrics_dict(self, names, preds, probs, labels):
        """Per-sample breakdown used by save_results()'s save_detailed_metrics output.

        For residue-level tasks, each (pred, prob, label) here is one RNA's array of
        per-residue values, so task.compute_one_metric's sklearn metrics (accuracy, f1,
        mcc, auc, ...) are meaningful. For graph-level tasks (e.g. rna_ligand),
        model.inference() doesn't split per RNA -- each is a bare scalar/row, and those
        metrics need many samples to mean anything (accuracy_score outright rejects a
        scalar). Record the raw prediction there instead of forcing a metric onto n=1.
        """
        if self.model.graph_level:
            # multi-label tasks predict/label a multi-hot vector per RNA rather than a
            # single class index (e.g. rna_ligand) -- .tolist()/array_equal
            # handle both scalar and vector preds/labels uniformly.
            return {
                name: {
                    "pred": np.asarray(pred).tolist(),
                    "prob": np.asarray(prob).tolist(),
                    "label": np.asarray(label).tolist(),
                    "correct": bool(np.array_equal(pred, label)),
                }
                for name, pred, prob, label in zip(names, preds, probs, labels)
            }
        return {
            name: self.task.compute_one_metric(pred, prob, label)
            for name, pred, prob, label in zip(names, preds, probs, labels)
        }

    def save_results(self):
        """Save final results and metrics"""
        # Final evaluation
        test_metrics = self.model.evaluate(self.task)

        # Get detailed predictions
        _, all_preds, all_probs, all_labels = self.model.inference(self.task.test_dataloader)

        if self.save_detailed_metrics:
            rna_names = [rna.name for batch in self.task.test_dataloader for rna in batch['rna']]
            preds_dict = self._detailed_metrics_dict(rna_names, all_preds, all_probs, all_labels)

            os.makedirs("save_detailed_metrics", exist_ok=True)
            with open(f"save_detailed_metrics/{self.exp_name}_results.json", "w") as f:
                json.dump(preds_dict, f, indent=2)

            # Same per-sample breakdown, computed on the val split
            _, val_preds, val_probs, val_labels = self.model.inference(self.task.val_dataloader)
            val_rna_names = [rna.name for batch in self.task.val_dataloader for rna in batch['rna']]
            val_preds_dict = self._detailed_metrics_dict(val_rna_names, val_preds, val_probs, val_labels)

            with open(f"save_detailed_metrics/{self.exp_name}_val_results.json", "w") as f:
                json.dump(val_preds_dict, f, indent=2)

        results = self._results_dict(test_metrics)

        # Save to file
        os.makedirs(f"results/{self.wandb_project}", exist_ok=True)
        with open(f"results/{self.wandb_project}/{self.exp_name}_results.json", "w") as f:
            json.dump(results, f, indent=2)
        # The run is complete: its per-epoch partial results file is superseded.
        partial_path = self._partial_results_path()
        if os.path.exists(partial_path):
            os.remove(partial_path)

        # Print final metrics
        print("\nFinal Test Results:")
        for k, v in test_metrics.items():
            print(k, v)
            # print(f"Test {k}: {v:.4f}")

    def _partial_results_path(self):
        # Not matched by the table builders' "*_results.json" globs, so an unfinished run is
        # never mistaken for a finished one.
        return f"results/{self.wandb_project}/{self.exp_name}_results_partial.json"

    def _save_partial_results(self, last_epoch, selected_epoch):
        """Write the results so far after every epoch, so a run killed before save_results()
        (e.g. at its Slurm time limit) still leaves usable results.

        Same layout as the final <exp_name>_results.json, written atomically to
        <exp_name>_results_partial.json (deleted once save_results() writes the final file).
        test_metrics are the per-epoch test metrics logged at *selected_epoch* (the best-val
        epoch so far in "best_val" mode, the last epoch in "last_epoch" mode) -- the weights
        save_results() would evaluate had the run ended here; empty when log_test_metrics is
        off. The "partial" block records how far the run got.
        """
        test_metrics = {}
        if self.log_test_metrics and selected_epoch is not None:
            entry = next(e for e in self.training_log if e["epoch"] == selected_epoch)
            test_metrics = {k[len("test_"):]: v for k, v in entry.items() if k.startswith("test_")}
        results = self._results_dict(test_metrics)
        results["partial"] = {
            "last_completed_epoch": last_epoch,
            "selected_epoch": selected_epoch,
            "max_epochs": self.epochs,
        }
        path = self._partial_results_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp_path = f"{path}.tmp"
        with open(tmp_path, "w") as f:
            json.dump(results, f, indent=2)
        os.replace(tmp_path, path)

    def _results_dict(self, test_metrics):
        """Results JSON content: test metrics, training history and hyperparameters."""
        results = {
            "test_metrics": test_metrics,
            "training_history": self.training_log,
            "hyperparameters": {
                "learning_rate": self.learning_rate,
                "num_classes": self.model.num_classes,
                "graph_level": self.model.graph_level,
                "num_layers": self.model.num_layers,
                "dropout_rate": self.model.dropout_rate,
                "multi_label": self.model.multi_label,
                "model_selection": self.model_selection,
            },
        }

        if self.representation.name == "gvp_graph":
            results["node_in_dim"] = self.model.node_in_dim
            results["node_h_dim"] = self.model.node_h_dim
            results["edge_in_dim"] = self.model.edge_in_dim
            results["edge_h_dim"] = self.model.edge_h_dim
        else:
            results["num_node_features"] = self.model.num_node_features
            results["hidden_channels"] = self.model.hidden_channels

        for hparam in self.additional_hyperparameters:
            results["hyperparameters"][hparam] = self.additional_hyperparameters[hparam]
        return results

def set_seed(seed):
    """Set all random seeds for reproducibility"""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
