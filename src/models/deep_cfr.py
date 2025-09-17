"""Deep CFR Implementierung mit Diagnostics und Replay Buffern.

Enthält:
- Dual-Netz (Advantage + Strategy)
- Reservoir- bzw. FIFO-Replay-Buffer
- Konfigurierbare Architektur und Trainer-Parameter
- Checkpoints und JSONL-Metriken
- Optionales Gradient Clipping
"""
from __future__ import annotations

import json
import logging
import math
import os
import random
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, TYPE_CHECKING

import numpy as np

logger = logging.getLogger(__name__)

try:  # pragma: no cover
    import tensorflow as tf
    from tensorflow.keras import layers, optimizers, losses
    TF_AVAILABLE = True
except Exception as _e:  # pragma: no cover
    TF_AVAILABLE = False
    _tf_error = _e
    class _Stub:  # type: ignore
        pass
    layers = optimizers = losses = _Stub()  # type: ignore

if TYPE_CHECKING:  # nur für Typchecker, zur Laufzeit ignoriert
    import tensorflow as tf  # noqa: F401
    from tensorflow.keras import Model  # type: ignore


@dataclass
class DeepCFRNetworkConfig:
    hidden_layers: List[int] = field(default_factory=lambda: [256, 128, 64])
    activation: str = "relu"
    dropout: float = 0.0
    l2_reg: float = 0.0
    advantage_loss: str = "mse"
    strategy_loss: str = "kl"  # 'kl' oder 'ce'
    learning_rate: float = 1e-3
    optimizer: str = "adam"


@dataclass
class DeepCFRTrainerConfig:
    iterations: int = 3000
    traversals_per_iter: int = 32
    advantage_batch_size: int = 128
    strategy_batch_size: int = 128
    advantage_buffer_capacity: int = 40000
    strategy_buffer_capacity: int = 40000
    reservoir_sampling: bool = True
    min_buffer_warmup: int = 500
    advantage_updates_per_iter: int = 3
    strategy_updates_per_iter: int = 2
    gradient_clip_norm: Optional[float] = 5.0
    seed: Optional[int] = 42
    checkpoint_interval: int = 1000
    diagnostics_dir: Optional[str] = None
    save_checkpoints: bool = True
    save_json_metrics: bool = True
    exploration_epsilon: float = 0.05
    exploration_decay: Optional[float] = None
    min_exploration: float = 0.01


class ReservoirReplayBuffer:
    def __init__(self, capacity: int, reservoir: bool = True) -> None:
        self.capacity = capacity
        self.reservoir = reservoir
        self.data: List[Tuple[np.ndarray, np.ndarray]] = []
        self.n_seen = 0

    def add(self, x: np.ndarray, y: np.ndarray) -> None:
        if not self.reservoir:
            if len(self.data) >= self.capacity:
                self.data.pop(0)
            self.data.append((x, y))
            return
        self.n_seen += 1
        if len(self.data) < self.capacity:
            self.data.append((x, y))
        else:
            j = random.randint(0, self.n_seen - 1)
            if j < self.capacity:
                self.data[j] = (x, y)

    def sample(self, batch_size: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if not self.data:
            return None
        batch = random.sample(self.data, k=min(batch_size, len(self.data)))
        xs = np.stack([b[0] for b in batch])
        ys = np.stack([b[1] for b in batch])
        return xs, ys

    def __len__(self) -> int:  # pragma: no cover
        return len(self.data)


class DeepCFRDualNetwork:
    def __init__(self, input_dim: int, num_actions: int, cfg: DeepCFRNetworkConfig, clipnorm: Optional[float] = None) -> None:
        if not TF_AVAILABLE:
            raise ImportError(f"TensorFlow nicht verfügbar: {_tf_error}")
        self.input_dim = input_dim
        self.num_actions = num_actions
        self.cfg = cfg
        self.clipnorm = clipnorm
        self._build()

    def _build(self) -> None:
        reg = tf.keras.regularizers.l2(self.cfg.l2_reg) if self.cfg.l2_reg > 0 else None
        self.advantage_net = self._mlp("advantage", reg)
        self.strategy_net = self._mlp("strategy", reg)
        opt_adv = self._make_optimizer()
        opt_strat = self._make_optimizer()
        self.advantage_net.compile(optimizer=opt_adv, loss=self.cfg.advantage_loss)
        strat_loss = losses.KLDivergence() if self.cfg.strategy_loss == "kl" else "categorical_crossentropy"
        self.strategy_net.compile(optimizer=opt_strat, loss=strat_loss)

    def _mlp(self, name: str, reg):
        inputs = layers.Input(shape=(self.input_dim,), name=f"{name}_in")
        x = inputs
        for i, units in enumerate(self.cfg.hidden_layers):
            x = layers.Dense(units, activation=self.cfg.activation, kernel_regularizer=reg, name=f"{name}_dense_{i}")(x)
            if self.cfg.dropout > 0:
                x = layers.Dropout(self.cfg.dropout, name=f"{name}_dropout_{i}")(x)
        if name == "advantage":
            out = layers.Dense(self.num_actions, activation="linear", name=f"{name}_out")(x)
        else:
            out = layers.Dense(self.num_actions, activation="softmax", name=f"{name}_out")(x)
        return tf.keras.Model(inputs, out, name=f"{name}_net")

    def _make_optimizer(self):  # pragma: no cover
        lr = self.cfg.learning_rate
        common_kwargs = {"learning_rate": lr}
        if self.clipnorm is not None:
            common_kwargs["clipnorm"] = self.clipnorm
        if self.cfg.optimizer == "adam":
            return tf.keras.optimizers.Adam(**common_kwargs)
        if self.cfg.optimizer == "rmsprop":
            return tf.keras.optimizers.RMSprop(**common_kwargs)
        if self.cfg.optimizer == "sgd":
            return tf.keras.optimizers.SGD(momentum=0.9, **common_kwargs)
        return tf.keras.optimizers.Adam(**common_kwargs)


class DeepCFRTrainer:
    def __init__(self,
                 input_dim: int,
                 num_actions: int,
                 net_cfg: Optional[DeepCFRNetworkConfig] = None,
                 trainer_cfg: Optional[DeepCFRTrainerConfig] = None) -> None:
        self.net_cfg = net_cfg or DeepCFRNetworkConfig()
        self.cfg = trainer_cfg or DeepCFRTrainerConfig()
        if self.cfg.seed is not None:
            self._set_seed(self.cfg.seed)
        self.network = DeepCFRDualNetwork(input_dim, num_actions, self.net_cfg, clipnorm=self.cfg.gradient_clip_norm)
        self.adv_buffer = ReservoirReplayBuffer(self.cfg.advantage_buffer_capacity, self.cfg.reservoir_sampling)
        self.strat_buffer = ReservoirReplayBuffer(self.cfg.strategy_buffer_capacity, self.cfg.reservoir_sampling)
        self.iteration = 0
        self.metrics = []  # type: List[Dict[str, Any]]
        if self.cfg.diagnostics_dir is None:
            root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
            self.cfg.diagnostics_dir = os.path.join(root, "experiments", "logs", "deep_cfr")
        os.makedirs(self.cfg.diagnostics_dir, exist_ok=True)

    @staticmethod
    def _set_seed(seed: int) -> None:  # pragma: no cover
        random.seed(seed)
        np.random.seed(seed)
        if TF_AVAILABLE:
            tf.random.set_seed(seed)

    def train(self, traversal_fn) -> Dict[str, Any]:
        start = time.time()
        for self.iteration in range(1, self.cfg.iterations + 1):
            samples = traversal_fn(self.cfg.traversals_per_iter)
            adv_added, strat_added = self._ingest(samples)
            adv_loss, strat_loss = self._maybe_updates()
            if self.cfg.exploration_decay:
                self.cfg.exploration_epsilon = max(
                    self.cfg.min_exploration,
                    self.cfg.exploration_epsilon - self.cfg.exploration_decay,
                )
            m = {
                "iter": self.iteration,
                "adv_buffer": len(self.adv_buffer),
                "strat_buffer": len(self.strat_buffer),
                "adv_loss": adv_loss,
                "strat_loss": strat_loss,
                "epsilon": self.cfg.exploration_epsilon,
                "adv_added": adv_added,
                "strat_added": strat_added,
                "elapsed_s": time.time() - start,
            }
            self.metrics.append(m)
            if self.iteration % 200 == 0:
                logger.info(
                    f"DeepCFR iter={self.iteration} adv_loss={adv_loss:.4f} strat_loss={strat_loss:.4f} buffers=({len(self.adv_buffer)},{len(self.strat_buffer)})"
                )
            if self.cfg.save_json_metrics and (self.iteration % 100 == 0 or self.iteration == self.cfg.iterations):
                self._persist_metrics()
            if self.cfg.save_checkpoints and self.iteration % self.cfg.checkpoint_interval == 0:
                self._save_checkpoint()
        total = time.time() - start
        summary = {
            "total_time_s": total,
            "final_iteration": self.cfg.iterations,
            "final_adv_loss": self.metrics[-1]["adv_loss"],
            "final_strat_loss": self.metrics[-1]["strat_loss"],
        }
        logger.info(f"Deep CFR Training abgeschlossen in {total:.2f}s")
        return summary

    def act(self, features: np.ndarray) -> int:
        probs = self.strategy_probs(features)
        if random.random() < self.cfg.exploration_epsilon:
            return random.randrange(len(probs))
        return int(np.argmax(probs))

    def strategy_probs(self, features: np.ndarray) -> np.ndarray:
        arr = features.reshape(1, -1)
        preds = self.network.strategy_net.predict(arr, verbose=0)[0]
        return preds / (preds.sum() + 1e-9)

    def _ingest(self, samples: List[Tuple[np.ndarray, np.ndarray, np.ndarray]]) -> Tuple[int, int]:
        a_add = 0
        s_add = 0
        for feat, adv, strat in samples:
            if adv is not None:
                self.adv_buffer.add(feat.astype(np.float32), adv.astype(np.float32))
                a_add += 1
            if strat is not None:
                self.strat_buffer.add(feat.astype(np.float32), strat.astype(np.float32))
                s_add += 1
        return a_add, s_add

    def _maybe_updates(self) -> Tuple[float, float]:
        adv_loss = math.nan
        strat_loss = math.nan
        if len(self.adv_buffer) >= self.cfg.min_buffer_warmup:
            adv_loss = self._multi_update(self.network.advantage_net, self.adv_buffer, self.cfg.advantage_batch_size, self.cfg.advantage_updates_per_iter)
        if len(self.strat_buffer) >= self.cfg.min_buffer_warmup:
            strat_loss = self._multi_update(self.network.strategy_net, self.strat_buffer, self.cfg.strategy_batch_size, self.cfg.strategy_updates_per_iter)
        return adv_loss, strat_loss

    def _multi_update(self, net, buffer: ReservoirReplayBuffer, batch_size: int, steps: int) -> float:
        losses: List[float] = []
        for _ in range(steps):
            batch = buffer.sample(batch_size)
            if batch is None:
                break
            xs, ys = batch
            hist = net.fit(xs, ys, epochs=1, verbose=0, batch_size=min(batch_size, len(xs)))
            losses.append(float(hist.history['loss'][0]))
        return float(np.mean(losses)) if losses else math.nan

    def _save_checkpoint(self) -> None:  # pragma: no cover
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        base = os.path.join(self.cfg.diagnostics_dir or '.', f"deepcfr_ckpt_{self.iteration}_{ts}")
        try:
            self.network.advantage_net.save(base + "_adv.keras")
            self.network.strategy_net.save(base + "_strat.keras")
            with open(base + "_cfg.json", 'w') as f:
                json.dump({
                    'net_cfg': self.net_cfg.__dict__,
                    'trainer_cfg': {k: v for k, v in self.cfg.__dict__.items() if k != 'diagnostics_dir'}
                }, f, indent=2)
            logger.info(f"DeepCFR Checkpoint gespeichert: {base}")
        except Exception as e:
            logger.warning(f"Checkpoint speichern fehlgeschlagen: {e}")

    def _persist_metrics(self) -> None:  # pragma: no cover
        if not self.metrics:
            return
        path = os.path.join(self.cfg.diagnostics_dir or '.', 'deepcfr_metrics.jsonl')
        try:
            with open(path, 'a') as f:
                for m in self.metrics[-100:]:
                    f.write(json.dumps(m) + "\n")
        except Exception as e:
            logger.warning(f"Metriken schreiben fehlgeschlagen: {e}")


def dummy_traversal_fn(num_samples: int, input_dim: int = 64, num_actions: int = 3) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    samples: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for _ in range(num_samples):
        feat = np.random.randn(input_dim).astype(np.float32)
        adv = np.random.randn(num_actions).astype(np.float32)
        strat = np.random.dirichlet(np.ones(num_actions)).astype(np.float32)
        samples.append((feat, adv, strat))
    return samples


def run_deep_cfr_demo(input_dim: int = 64, num_actions: int = 3) -> Dict[str, Any]:
    if not TF_AVAILABLE:
        raise ImportError(f"TensorFlow fehlt: {_tf_error}")
    trainer = DeepCFRTrainer(input_dim, num_actions)
    return trainer.train(lambda n: dummy_traversal_fn(n, input_dim, num_actions))


__all__ = [
    'DeepCFRNetworkConfig', 'DeepCFRTrainerConfig', 'DeepCFRDualNetwork', 'DeepCFRTrainer',
    'DeepCFRModel', 'train_deep_cfr', 'save_deep_cfr_model', 'load_deep_cfr_model', 'run_deep_cfr_demo'
]

# Ende des Moduls

# ------------------------------------------------------------
# Kompatibilitäts-Wrapper (legacy API)
# ------------------------------------------------------------

class DeepCFRModel:
    """Dünner Wrapper um den neuen Trainer für rückwärtskompatible Nutzung.

    Bietet die alten Attribute advantage_net / strategy_net und eine act()-Methode.
    """
    def __init__(self, trainer: DeepCFRTrainer):
        self.trainer = trainer
        self.advantage_net = trainer.network.advantage_net
        self.strategy_net = trainer.network.strategy_net

    def act(self, features: np.ndarray) -> int:
        return self.trainer.act(features)

    def strategy_probs(self, features: np.ndarray) -> np.ndarray:
        return self.trainer.strategy_probs(features)


def _build_trainer_from_params(num_iterations: int, network_params: Optional[Dict[str, Any]] = None) -> DeepCFRTrainer:
    net_cfg = DeepCFRNetworkConfig()
    trainer_cfg = DeepCFRTrainerConfig()
    # Map network params falls vorhanden
    if network_params:
        # Erlaube beide Schlüssel (dropout_rate vs dropout)
        if 'hidden_layers' in network_params:
            net_cfg.hidden_layers = list(network_params['hidden_layers'])
        if 'activation' in network_params:
            net_cfg.activation = network_params['activation']
        if 'dropout_rate' in network_params:
            net_cfg.dropout = network_params['dropout_rate']
        if 'dropout' in network_params:
            net_cfg.dropout = network_params['dropout']
        if 'l2_reg' in network_params:
            net_cfg.l2_reg = float(network_params['l2_reg'])
        if 'learning_rate' in network_params:
            net_cfg.learning_rate = float(network_params['learning_rate'])
        if 'optimizer' in network_params:
            net_cfg.optimizer = network_params['optimizer']
    # Iterationen setzen (Synonym num_iterations / iterations)
    trainer_cfg.iterations = int(num_iterations)
    # Kleinere Default-Anpassungen für Smoke-Runs
    trainer_cfg.traversals_per_iter = min(trainer_cfg.traversals_per_iter, 16)
    trainer_cfg.min_buffer_warmup = min(trainer_cfg.min_buffer_warmup, 200)
    trainer_cfg.checkpoint_interval = max(200, trainer_cfg.checkpoint_interval)
    trainer = DeepCFRTrainer(input_dim=64, num_actions=3, net_cfg=net_cfg, trainer_cfg=trainer_cfg)
    return trainer


def train_deep_cfr(game_state: Any = None, num_iterations: int = 50, network_params: Optional[Dict[str, Any]] = None) -> DeepCFRModel:
    """Kompatible Wrapper-Funktion für bestehende Pipeline.

    game_state wird aktuell nicht genutzt (Traversal-Logik placeholder).
    """
    if not TF_AVAILABLE:
        raise ImportError(f"TensorFlow fehlt: {_tf_error}")
    trainer = _build_trainer_from_params(num_iterations, network_params)
    trainer.train(lambda n: dummy_traversal_fn(n, input_dim=trainer.network.input_dim, num_actions=trainer.network.num_actions))
    return DeepCFRModel(trainer)


def save_deep_cfr_model(model: DeepCFRModel, filename: str) -> str:
    base_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 'experiments', 'models')
    os.makedirs(base_dir, exist_ok=True)
    ts = datetime.utcnow().strftime('%Y%m%d_%H%M%S')
    base = os.path.join(base_dir, f"{filename}_{ts}")
    try:
        model.advantage_net.save(base + '_adv.keras')
        model.strategy_net.save(base + '_strat.keras')
        meta = {
            'network_config': model.trainer.net_cfg.__dict__,  # type: ignore[attr-defined]
            'trainer_config': {k: v for k, v in model.trainer.cfg.__dict__.items() if k != 'diagnostics_dir'}  # type: ignore[attr-defined]
        }
        with open(base + '_meta.json', 'w') as f:
            json.dump(meta, f, indent=2)
        logger.info(f"DeepCFR Modelle gespeichert unter {base}_*.keras")
    except Exception as e:
        logger.error(f"Speichern fehlgeschlagen: {e}")
    return base


def load_deep_cfr_model(base_path: str) -> DeepCFRModel:
    if not TF_AVAILABLE:
        raise ImportError(f"TensorFlow fehlt: {_tf_error}")
    adv_path = base_path + '_adv.keras'
    strat_path = base_path + '_strat.keras'
    cfg_path = base_path + '_meta.json'
    # Fallback auf ältere/alternative Suffixe (_advantage/_strategy)
    if not (os.path.exists(adv_path) and os.path.exists(strat_path)):
        alt_adv = base_path + '_advantage.keras'
        alt_strat = base_path + '_strategy.keras'
        if os.path.exists(alt_adv) and os.path.exists(alt_strat):
            adv_path, strat_path = alt_adv, alt_strat
        else:
            raise FileNotFoundError(
                f"Erwarte Dateien {adv_path} & {strat_path} oder {alt_adv} & {alt_strat}")
    try:
        adv_net = tf.keras.models.load_model(adv_path)
        strat_net = tf.keras.models.load_model(strat_path)
    except Exception as e:
        raise RuntimeError(f"Laden fehlgeschlagen: {e}")
    # Dimensionen aus Netzen
    input_dim = adv_net.input_shape[1]
    num_actions = adv_net.output_shape[1]
    trainer = DeepCFRTrainer(input_dim, num_actions)
    trainer.network.advantage_net = adv_net
    trainer.network.strategy_net = strat_net
    # Versuche Meta einzulesen (optional)
    try:
        if os.path.exists(cfg_path):
            with open(cfg_path) as f:
                meta = json.load(f)
                # Keine automatische Rekonstruktion aller Felder (out-of-scope)
    except Exception:
        pass
    return DeepCFRModel(trainer)
