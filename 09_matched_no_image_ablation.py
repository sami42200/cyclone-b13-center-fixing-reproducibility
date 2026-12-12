"""Train a matched constant-image control and score the locked B13 test cases.

Kaggle GPU script. Run after stages 1--5 and before interpreting the manuscript's
image contribution. This is a NEW experiment; its results are not in the submitted
paper. Both arms use the same CNN class, numerical features, split, optimizer,
batch size, seeds and validation selection. The control replaces every image with
170 K, which becomes zero after the network's fixed normalization.
"""
from pathlib import Path
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import torch
from pyproj import Geod
from torch import nn

STUDY = Path('/kaggle/working/tc_full_rebuild_v1')
EXP = Path('/kaggle/working/tc_b13_expansion_v1')
OUT = EXP / 'matched_no_image_ablation_v1'
OUT.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device('cuda:0')
assert torch.cuda.is_available(), 'Enable the Kaggle T4 GPU'
GEOD = Geod(ellps='WGS84')
SEEDS = (42, 123)
WEIGHT_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

core_path = EXP / 'validated_models/inference_core.py'
namespace = {}
exec(compile(core_path.read_text(), str(core_path), 'exec'), namespace)
CNN = namespace['RestoredSpatialCNN']
features = namespace['original_features']
prep = joblib.load(EXP / 'validated_models/cnn_numeric_preprocessing.joblib')
ridge = joblib.load(STUDY / 'ridge_train_only.joblib')
scale = prep['residual_scale']
scaler = prep['numeric_scaler']
manifest = pd.read_csv(STUDY / 'split_manifest.csv', low_memory=False)
valid = np.load(STUDY / 'valid.npy', mmap_mode='r')
assert len(manifest) == len(valid) == 23815
train_ids = np.flatnonzero(manifest.split.eq('train').to_numpy() & (valid == 1))
val_ids = np.flatnonzero(manifest.split.eq('val').to_numpy() & (valid == 1))
assert (len(train_ids), len(val_ids)) == (16112, 3473)
assert set(zip(manifest.iloc[train_ids].basin, manifest.iloc[train_ids].storm)).isdisjoint(
    zip(manifest.iloc[val_ids].basin, manifest.iloc[val_ids].storm))

def inputs(ids):
    frame = manifest.iloc[ids].reset_index(drop=True)
    x = features(frame)
    numeric = torch.as_tensor(scaler.transform(x).astype(np.float32), device=DEVICE)
    baseline = ridge.predict(x).astype(np.float32)
    return frame, numeric, baseline

train, x_train, ridge_train = inputs(train_ids)
val, x_val, ridge_val = inputs(val_ids)
target = train[['target_dx', 'target_dy']].to_numpy(dtype=np.float32)
y_train = torch.as_tensor((target - ridge_train) / scale, device=DEVICE)
assert torch.isfinite(y_train).all() and torch.isfinite(x_train).all()

def geodesic_errors(frame, displacement):
    east, north = np.asarray(displacement, dtype=float).T
    lon, lat, _ = GEOD.fwd(frame.prior_lon.to_numpy(), frame.prior_lat.to_numpy(),
                           np.degrees(np.arctan2(east, north)), 1000 * np.hypot(east, north))
    _, _, metres = GEOD.inv(lon, lat, frame.target_lon.to_numpy(), frame.target_lat.to_numpy())
    return metres / 1000, lon, lat

def storm_macro(frame, errors):
    return float(frame[['basin', 'storm']].assign(error_km=errors)
                 .groupby(['basin', 'storm']).error_km.mean().groupby(level=0).mean().mean())

def constant_images(n):
    return torch.full((n, 1, 128, 128), 170.0, dtype=torch.float32, device=DEVICE)

@torch.inference_mode()
def corrections(model, numeric):
    model.eval()
    chunks = [model(constant_images(len(batch)), batch).cpu().numpy()
              for batch in numeric.split(128)]
    return np.concatenate(chunks) * scale

reference = storm_macro(val, geodesic_errors(val, ridge_val)[0])
assert abs(reference - 42.2638) < 0.01, reference
model_val = {}
receipts = []
for seed in SEEDS:
    torch.manual_seed(seed)
    model = CNN().to(DEVICE)
    nn.init.zeros_(model.head[-1].weight)
    nn.init.zeros_(model.head[-1].bias)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)
    best, stale, best_epoch = float('inf'), 0, None
    best_path = OUT / f'constant_image_seed{seed}.pt'
    for epoch in range(18):
        if stale >= 5:
            break
        model.train()
        order = torch.randperm(len(train), generator=torch.Generator().manual_seed(seed + epoch))
        for idx_cpu in order.split(64):
            idx = idx_cpu.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            pred = model(constant_images(len(idx)), x_train[idx])
            loss = nn.functional.smooth_l1_loss(pred, y_train[idx]) + 0.002 * pred.square().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        correction = corrections(model, x_val)
        score = storm_macro(val, geodesic_errors(val, ridge_val + correction)[0])
        if score < best - 0.005:
            best, stale, best_epoch = score, 0, epoch + 1
            torch.save({'model': model.state_dict(), 'epoch': best_epoch}, best_path)
        else:
            stale += 1
        print(f'NO-IMAGE seed {seed} epoch {epoch+1}: validation {score:.4f} km; best {best:.4f}', flush=True)
    state = torch.load(best_path, map_location='cpu', weights_only=True)
    model.load_state_dict(state['model'], strict=True)
    model_val[seed] = corrections(model, x_val)
    receipts.append({'seed': seed, 'selected_epoch': best_epoch,
                     'validation_storm_macro_km_unweighted': best,
                     'checkpoint_sha256': sha(best_path)})
    del model, optimizer
    torch.cuda.empty_cache()

ensemble_val = np.mean(np.stack([model_val[s] for s in SEEDS]), axis=0)
weights = {}
selection = []
for basin in ('AU', 'WP'):
    mask = val.basin.eq(basin).to_numpy()
    scores = []
    for weight in WEIGHT_GRID:
        errors = geodesic_errors(val, ridge_val + weight * ensemble_val)[0]
        storm_means = val.loc[mask, ['basin', 'storm']].assign(error_km=errors[mask])
        score = float(storm_means.groupby('storm').error_km.mean().mean())
        selection.append({'basin': basin, 'weight': weight, 'validation_storm_mean_km': score})
        scores.append(score)
    weights[basin] = WEIGHT_GRID[int(np.argmin(scores))]
pd.DataFrame(selection).to_csv(OUT / 'validation_weight_selection.csv', index=False)

main = pd.read_csv(EXP / 'stage5_b13_test/test_predictions.csv')
assert len(main) == 276 and main.manifest_index.is_unique
assert main.status.eq('ok_exact').all()
ids = main.manifest_index.to_numpy(dtype=int)
test, x_test, ridge_test = inputs(ids)
assert np.array_equal(test.basin.to_numpy(), main.basin.to_numpy())
assert np.array_equal(test.storm.to_numpy(), main.storm.to_numpy())
model_test = {}
for seed in SEEDS:
    model = CNN().to(DEVICE).eval()
    model.load_state_dict(torch.load(OUT / f'constant_image_seed{seed}.pt',
                                     map_location='cpu', weights_only=True)['model'], strict=True)
    model_test[seed] = corrections(model, x_test)
    del model
ensemble_test = np.mean(np.stack([model_test[s] for s in SEEDS]), axis=0)
weight_array = main.basin.map(weights).to_numpy(dtype=np.float32)[:, None]
errors, lon, lat = geodesic_errors(test, ridge_test + weight_array * ensemble_test)
paired = main[['manifest_index', 'basin', 'storm', 'slot', 'time', 'status',
               'source_utc', 'target_lon', 'target_lat', 'ridge_error_km',
               'b13_ensemble_error_km']].copy()
paired['constant_image_weight'] = weight_array[:, 0]
paired['constant_image_lon'] = lon
paired['constant_image_lat'] = lat
paired['constant_image_error_km'] = errors
paired.to_csv(OUT / 'matched_test_predictions.csv', index=False)

storm_rows = paired.groupby(['basin', 'storm'], as_index=False).agg(
    frames=('manifest_index', 'size'),
    b13_km=('b13_ensemble_error_km', 'mean'),
    constant_image_km=('constant_image_error_km', 'mean'))
assert storm_rows.groupby('basin').storm.nunique().to_dict() == {'AU': 33, 'WP': 59}
assert storm_rows.frames.eq(3).all()
storm_rows['b13_gain_over_constant_km'] = storm_rows.constant_image_km - storm_rows.b13_km
storm_rows.to_csv(OUT / 'matched_storm_results.csv', index=False)

summary = []
for basin, group in storm_rows.groupby('basin', sort=True):
    gain = group.b13_gain_over_constant_km.to_numpy()
    draws = np.random.default_rng(20261206).integers(0, len(gain), size=(20000, len(gain)))
    lo, hi = np.quantile(gain[draws].mean(axis=1), [0.025, 0.975])
    summary.append({'basin': basin, 'storms': len(group), 'frames': int(group.frames.sum()),
                    'b13_km': group.b13_km.mean(), 'constant_image_km': group.constant_image_km.mean(),
                    'b13_gain_over_constant_km': gain.mean(), 'ci95_low': lo, 'ci95_high': hi,
                    'storms_b13_better_pct': 100 * (gain > 0).mean()})
pd.DataFrame(summary).to_csv(OUT / 'matched_summary.csv', index=False)
receipt = {'description': 'New matched-architecture constant-image control, not in submitted manuscript',
           'image_channel_kelvin': 170.0, 'architecture': 'RestoredSpatialCNN',
           'training_seeds': list(SEEDS), 'max_epochs': 18, 'patience': 5,
           'batch_size': 64, 'lr': 3e-4, 'weight_decay': 1e-3,
           'validation_weight_grid': list(WEIGHT_GRID), 'chosen_weights': weights,
           'validation_models': receipts,
           'frozen_case_sha256': sha(EXP / 'frozen_cases.csv'),
           'original_test_predictions_sha256': sha(EXP / 'stage5_b13_test/test_predictions.csv')}
(OUT / 'protocol_and_hashes.json').write_text(json.dumps(receipt, indent=2, sort_keys=True))
print(pd.DataFrame(summary).round(3).to_string(index=False), flush=True)
print('MATCHED ABLATION SAVED:', OUT, flush=True)
