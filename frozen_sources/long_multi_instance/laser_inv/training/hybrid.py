"""Fixed-device pathwise supervision; small tests do not certify long-horizon training."""
from collections import deque
from dataclasses import replace
from pathlib import Path

import torch

from .continuous import require_finite
from ..physics.observables import laser_observable_losses
from ..simulator.laser_s_torch import simulate_laser_s
from ..simulator.single_pulse import (
    AVERAGING_WINDOW, DATA_PROTOCOL_VERSION, DIAGNOSTIC_VERSION, GRADIENT_MODE,
    DiagnosticRules, protocol_sha256,
)

WEIGHTS = {'classification': 1., 'generation': 1., 'curve': 1., 'i0': 4., 'width': 1.}


def validate_training_config(config, rules=DiagnosticRules()):
    if (config.round_trips != rules.max_round_trips
            or config.average_round_trips != rules.average_round_trips
            or config.checkpoint_round_trips != 0):
        raise ValueError('physical training requires the adaptive prefix horizon and no checkpoints')


def single_physics_terms(lengths, batch, index, physics, config,
                         power_floors=(1e-12, 1e-12), *, return_curves=False,
                         initial_field=None, initial_rng_state=None,
                         prefix_curves=None, prefix_round_trips=0):
    result = simulate_laser_s(lengths, config, physics, initial_field=initial_field,
                              initial_rng_state=initial_rng_state)
    if prefix_curves is not None:
        total = prefix_round_trips + config.average_round_trips
        result = {**result, **{
            name: (prefix_round_trips * prefix_curves[name]
                   + config.average_round_trips * result[name]) / total
            for name in ('time_power_W', 'spectrum_fft_raw', 'window_bin_power_W',
                         'average_bin_power_W', 'spectrum_W_per_Hz',
                         'spectrum_W_per_nm', 'pulse_energy_J')
        }}
        result['round_trips'] += prefix_round_trips
        result['noise_draws_consumed'] += prefix_curves['noise_draws_consumed']
    t, p, tm = (item[index] for item in batch['time'])
    w, s, sm = (item[index] for item in batch['spectrum'])
    for observed_axis, simulated_axis in ((t, result['time_ps']*1e-12),
                                           (w, result['wavelength_nm']*1e-9)):
        if (observed_axis.shape != simulated_axis.shape or not torch.allclose(
                observed_axis.to(simulated_axis), simulated_axis, rtol=1e-6, atol=1e-18)):
            raise ValueError('observation axes must match simulator; supply a measurement operator otherwise')
    components = laser_observable_losses(
        t, result['time_power_W'], p, w, result['spectrum_W_per_nm'], s,
        time_mask=tm, spectrum_mask=sm, power_floors=power_floors,
        spectrum_center=physics.reference_wavelength_nm*1e-9)
    terms = {'curve': components['time_curve'] + components['spectrum_curve'],
             'i0': components['i0_time'] + components['i0_spectrum'],
             'width': components['width']}
    return (terms, result) if return_curves else terms


def tail_physics_terms(lengths, batch, index, physics, config, *, initial_field,
                       initial_rng_state=None, equilibration_round_trips=0,
                       power_floors=(1e-12, 1e-12), return_curves=False,
                       average_equilibration=False):
    """Differentiate only the configured tail after optional detached re-equilibration."""
    if type(equilibration_round_trips) is not int or equilibration_round_trips < 0:
        raise ValueError('equilibration_round_trips must be a nonnegative integer')
    if average_equilibration and (equilibration_round_trips == 0
                                  or config.average_round_trips != config.round_trips):
        raise ValueError('full average needs positive equilibration and an all-tail average')
    state = initial_field
    rng_state = initial_rng_state
    prefix = None
    if equilibration_round_trips:
        if state is None:
            raise ValueError('detached equilibration requires an initial_field')
        equilibration = replace(
            config, round_trips=equilibration_round_trips,
            average_round_trips=(equilibration_round_trips if average_equilibration
                                 else min(config.average_round_trips, equilibration_round_trips)),
            checkpoint_round_trips=0,
        )
        with torch.no_grad():
            equilibrated = simulate_laser_s(lengths.detach(), equilibration, physics,
                                            initial_field=state.detach(),
                                            initial_rng_state=rng_state)
            state = equilibrated['final_field']
            rng_state = equilibrated['final_rng_state']
            if average_equilibration:
                prefix = equilibrated
    if state is not None:
        state = state.detach()
    return single_physics_terms(
        lengths, batch, index, physics, config, power_floors,
        return_curves=return_curves, initial_field=state,
        initial_rng_state=rng_state, prefix_curves=prefix,
        prefix_round_trips=equilibration_round_trips if prefix is not None else 0)


def _connected_zero(lengths):
    zero = lengths.sum() * 0
    return {'curve': zero, 'i0': zero, 'width': zero}


def adaptive_steady_tail_terms(lengths, batch, index, physics, config, *, initial_field,
                               initial_rng_state, diagnostic_rules=DiagnosticRules(),
                               power_floors=(1e-12, 1e-12), return_curves=False):
    """Adaptive detached steady-state prefix followed by a differentiable 100-round tail."""
    validate_training_config(config, diagnostic_rules)
    complex_dtype = torch.complex64 if lengths.dtype == torch.float32 else torch.complex128
    state = initial_field.detach().to(device=lengths.device, dtype=complex_dtype)
    rng_state = initial_rng_state.detach().cpu()
    try:
        with torch.no_grad():
            prefix = simulate_laser_s(
                lengths.detach(), config, physics, mode='adaptive',
                diagnostic_rules=diagnostic_rules, initial_field=state,
                initial_rng_state=rng_state)
    except FloatingPointError:
        terms = _connected_zero(lengths)
        status = {'physical_applied': False, 'reason': 'nonfinite',
                  'prefix_round_trips': None, 'stable_single_pulse': 0}
        return (terms, None, status) if return_curves else (terms, status)
    if not prefix.get('statistical_steady_state_verified', False):
        reasons = prefix.get('diagnostics', {}).get('failure_reasons', [])
        reason = reasons[0] if reasons and reasons[0] != 'not_converged' else 'not_converged'
        terms = _connected_zero(lengths)
        status = {'physical_applied': False, 'reason': reason,
                  'prefix_round_trips': prefix.get('round_trips'),
                  'stable_single_pulse': int(prefix.get('stable_single_pulse', 0))}
        return (terms, prefix, status) if return_curves else (terms, status)
    tail_config = replace(config, round_trips=AVERAGING_WINDOW,
                          average_round_trips=AVERAGING_WINDOW,
                          checkpoint_round_trips=0)
    try:
        terms, tail = single_physics_terms(
            lengths, batch, index, physics, tail_config, power_floors,
            return_curves=True, initial_field=prefix['final_field'].detach(),
            initial_rng_state=prefix['final_rng_state'])
        require_finite(terms, 'steady-tail physical loss')
    except FloatingPointError:
        terms = _connected_zero(lengths)
        status = {'physical_applied': False, 'reason': 'nonfinite',
                  'prefix_round_trips': prefix['round_trips'],
                  'stable_single_pulse': int(prefix.get('stable_single_pulse', 0))}
        return (terms, None, status) if return_curves else (terms, status)
    status = {'physical_applied': True, 'reason': None,
              'prefix_round_trips': prefix['round_trips'],
              'stable_single_pulse': int(prefix.get('stable_single_pulse', 0))}
    return (terms, tail, status) if return_curves else (terms, status)


class PhysicalSkipMonitor:
    def __init__(self, window=100, max_rate=.10):
        self.window = window
        self.max_rate = max_rate
        self.history = deque(maxlen=window)

    def update(self, statuses):
        self.history.extend(not item['physical_applied'] for item in statuses)
        rate = sum(self.history) / len(self.history)
        if len(self.history) == self.window and rate > self.max_rate:
            raise RuntimeError('physical skip rate exceeds frozen 10% threshold')
        return rate

    def state_dict(self):
        return {'window': self.window, 'max_rate': self.max_rate,
                'history': list(self.history)}

    def load_state_dict(self, state):
        if state.get('window') != self.window or state.get('max_rate') != self.max_rate:
            raise ValueError('physical skip monitor configuration differs')
        history = state.get('history')
        if (not isinstance(history, list) or len(history) > self.window
                or any(type(value) is not bool for value in history)):
            raise ValueError('invalid physical skip monitor history')
        self.history.clear()
        self.history.extend(history)


def _uniform_batch_value(batch, key):
    if key not in batch:
        raise ValueError(f'physical training batch missing {key}')
    value = batch[key]
    if isinstance(value, torch.Tensor):
        values = value.detach().cpu().flatten().tolist()
    elif isinstance(value, (list, tuple)):
        values = list(value)
    else:
        return value
    if not values or any(item != values[0] for item in values[1:]):
        raise ValueError(f'physical training batch mixes {key}')
    return values[0]


def _validate_batch_protocol(batch, model):
    expected = {
        'data_protocol_version': DATA_PROTOCOL_VERSION,
        'data_protocol_sha256': protocol_sha256(),
        'diagnostic_version': DIAGNOSTIC_VERSION,
        'averaging_window': AVERAGING_WINDOW,
        'intended_training_gradient_mode': GRADIENT_MODE,
    }
    if getattr(model, 'task_version', None) is not None:
        expected['task_version'] = model.task_version
    for key, value in expected.items():
        if _uniform_batch_value(batch, key) != value:
            raise ValueError(f'physical training batch uses incompatible {key}')


def loss_terms(batch, model, physics_by_class, config, *, allowed_mask=None,
               power_floors=(1e-12, 1e-12), diagnostic_rules=DiagnosticRules(),
               skip_monitor):
    """Aligned simulation-grid observations only; real instruments need their operator.

    W/nm denotes repetition-averaged spectral density, never raw FFT bins or dBm.
    No hidden interpolation, per-curve normalization or sech shape training term.
    """
    validate_training_config(config, diagnostic_rules)
    if hasattr(model, 'select_training_batch'):
        batch, selected = model.select_training_batch(batch)
        allowed_mask = None if allowed_mask is None else allowed_mask[selected]
    if not isinstance(skip_monitor, PhysicalSkipMonitor):
        raise TypeError('physical training requires a persistent PhysicalSkipMonitor')
    _validate_batch_protocol(batch, model)
    if batch.get('units') != {'time': 'W', 'spectrum': 'W/nm'}:
        raise ValueError('physical supervision requires time W and spectrum W/nm')
    if len(physics_by_class) != len(model.decoder.edf_bounds_m):
        raise ValueError('one explicit physics configuration per decoder class required')
    for index, physics in enumerate(physics_by_class):
        groups = model.decoder.group_indices[index]
        if (not torch.allclose(groups, groups.new_tensor(physics.group_indices), rtol=0, atol=1e-7)
                or abs(float(model.decoder.fixed_delays_s[index])-physics.fixed_delay_s) > 1e-15):
            raise ValueError('decoder and simulator group-delay definitions differ')
    terms, lengths = model.training_loss(batch, allowed_mask=allowed_mask)
    components = []
    statuses = []
    if ('final_stable_field' not in batch or 'final_rng_state' not in batch
            or 'statistical_steady_state_verified' not in batch):
        raise ValueError('steady-tail training requires saved stable fields and RNG states')
    for index, row in enumerate(lengths):
        if not bool(batch['statistical_steady_state_verified'][index]):
            raise ValueError('training inputs must provide statistically steady saved fields')
        physics = physics_by_class[int(batch[getattr(model, 'class_key', 'device_ids')][index])]
        component, status = adaptive_steady_tail_terms(
            row, batch, index, physics, config,
            initial_field=batch['final_stable_field'][index],
            initial_rng_state=batch['final_rng_state'][index],
            diagnostic_rules=diagnostic_rules, power_floors=power_floors)
        components.append(component)
        statuses.append(status)
    terms.update({name: torch.stack([part[name] for part in components]).mean()
                  for name in ('curve', 'i0', 'width')})
    skip_monitor.update(statuses)
    return terms, lengths, statuses


def checked_update(terms, model, optimizer):
    optimizer.zero_grad(set_to_none=True)
    require_finite(terms, 'hybrid loss')
    total = sum(WEIGHTS[name]*value for name, value in terms.items())
    require_finite(total, 'total loss')
    total.backward()
    gradients = [p.grad for p in model.parameters() if p.requires_grad]
    if any(g is None for g in gradients):
        raise FloatingPointError('missing trainable gradient')
    require_finite(gradients, 'gradient')
    optimizer.step()
    require_finite(model.state_dict(), 'updated parameter')
    require_finite(optimizer.state_dict(), 'optimizer')
    return {name: float(value.detach()) for name, value in {**terms, 'total': total}.items()}


def _check_metadata(model, metadata):
    if metadata.get('model_type') != model.model_type:
        raise ValueError('checkpoint model type differs')
    task_version = getattr(model, 'task_version', None)
    required = ('data_version', 'simulation_config', 'physics', 'data_protocol_version',
                'data_protocol_sha256', 'diagnostic_version', 'averaging_window',
                'gradient_mode')
    if (metadata.get('data_protocol_version') != DATA_PROTOCOL_VERSION
            or metadata.get('data_protocol_sha256') != protocol_sha256()
            or metadata.get('diagnostic_version') != DIAGNOSTIC_VERSION
            or metadata.get('averaging_window') != AVERAGING_WINDOW
            or metadata.get('gradient_mode') != GRADIENT_MODE):
        raise ValueError('checkpoint uses an incompatible steady-state training protocol')
    if task_version is not None:
        from ..data.adjustable import OC_FRACTIONS
        if (metadata.get('task_version') != task_version
                or metadata.get('oc_fractions') != list(OC_FRACTIONS)):
            raise ValueError('checkpoint task or output-coupling order differs')
        simulation = metadata.get('simulation_config', {})
        if (simulation.get('round_trips') != DiagnosticRules().max_round_trips
                or simulation.get('average_round_trips') != AVERAGING_WINDOW
                or simulation.get('checkpoint_round_trips') != 0):
            raise ValueError('checkpoint simulation configuration is not steady100 production')
    else:
        if 'task_version' in metadata:
            raise ValueError('historical device model cannot load new length task')
        required += ('class_ids', 'catalog_sha256')
    for key in required:
        if key not in metadata:
            raise ValueError(f'checkpoint missing {key}')


def save_checkpoint(path, model, optimizer, metadata, *, skip_monitor):
    _check_metadata(model, metadata)
    if not isinstance(skip_monitor, PhysicalSkipMonitor):
        raise TypeError('checkpoint requires the physical skip monitor')
    state = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'metadata': metadata,
             'physical_skip_monitor': skip_monitor.state_dict(),
             'rng_cpu': torch.get_rng_state(),
             'rng_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
    require_finite(state, 'checkpoint')
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    torch.save(state, temporary)
    temporary.replace(path)


def restore_checkpoint(path, model, optimizer, expected_metadata, *, skip_monitor):
    _check_metadata(model, expected_metadata)
    if not isinstance(skip_monitor, PhysicalSkipMonitor):
        raise TypeError('checkpoint restore requires the physical skip monitor')
    state = torch.load(path, map_location='cpu', weights_only=False)
    require_finite(state, 'checkpoint')
    if state['metadata'] != expected_metadata or expected_metadata['model_type'] != model.model_type:
        raise ValueError('checkpoint configuration/catalog/data version differs')
    model.load_state_dict(state['model'])
    optimizer.load_state_dict(state['optimizer'])
    skip_monitor.load_state_dict(state['physical_skip_monitor'])
    torch.set_rng_state(state['rng_cpu'])
    if state['rng_cuda']:
        torch.cuda.set_rng_state_all(state['rng_cuda'])
    return state['metadata']
