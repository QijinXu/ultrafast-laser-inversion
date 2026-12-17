"""Joint device classification and two-dimensional conditional length generation.

Device rows must already pass catalog admission. Synthetic/reference rows can be
used for interface checks, but are not evidence of commercial-device behavior.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .dual_domain_encoder import DualDomainEncoder
from .edm import ConditionalEDM
from .rectified_flow import ConditionalRectifiedFlow

C_M_S = 299792458.


class DeviceLengthDecoder(nn.Module):
    """Bound EDF length and repetition rate, derive SMF by the group delay law."""

    def __init__(self, edf_bounds_m, group_indices, fixed_delays_s=None):
        super().__init__()
        bounds = torch.as_tensor(edf_bounds_m, dtype=torch.float64)
        groups = torch.as_tensor(group_indices, dtype=torch.float64)
        if bounds.ndim != 2 or bounds.shape[1] != 2 or len(bounds) == 0 or groups.shape != bounds.shape:
            raise ValueError('one EDF interval and two group indices per device tuple required')
        delays = torch.zeros(len(bounds), dtype=torch.float64) if fixed_delays_s is None else torch.as_tensor(
            fixed_delays_s, dtype=torch.float64)
        if (delays.shape != (len(bounds),) or not torch.isfinite(bounds).all()
                or not torch.isfinite(groups).all() or not torch.isfinite(delays).all()
                or not (bounds > 0).all() or not (bounds[:, 1] > bounds[:, 0]).all()
                or not (groups > 0).all() or not (delays >= 0).all()):
            raise ValueError('invalid finite positive length/group/delay specifications')
        if not ((groups[:, 0]*bounds[:, 1]/C_M_S + delays) < 1/40e6).all():
            raise ValueError('EDF range and fixed delay leave no positive SMF at 40 MHz')
        self.register_buffer('edf_bounds_m', bounds)
        self.register_buffer('group_indices', groups)
        self.register_buffer('fixed_delays_s', delays)

    def _rows(self, values, device_ids):
        if (values.ndim != 2 or values.shape[1] != 2 or not values.is_floating_point()
                or not torch.isfinite(values).all() or device_ids.shape != (len(values),)
                or device_ids.dtype != torch.long or not ((device_ids >= 0)
                & (device_ids < len(self.edf_bounds_m))).all()):
            raise ValueError('finite (batch,2) values and valid long device IDs required')
        return tuple(table.to(values)[device_ids] for table in (
            self.edf_bounds_m, self.group_indices, self.fixed_delays_s))

    def repetition_hz(self, lengths_m, device_ids):
        _, groups, delays = self._rows(lengths_m, device_ids)
        if not (lengths_m > 0).all():
            raise ValueError('lengths must be positive')
        return 1 / ((lengths_m * groups).sum(-1)/C_M_S + delays)

    def decode(self, latent, device_ids):
        bounds, groups, delays = self._rows(latent, device_ids)
        unit = latent.sigmoid()
        edf = bounds[:, 0] + (bounds[:, 1]-bounds[:, 0])*unit[:, 0]
        frequency = (30 + 10*unit[:, 1])*1e6
        smf = (C_M_S/frequency - groups[:, 0]*edf - C_M_S*delays)/groups[:, 1]
        return torch.stack((edf, smf), -1)

    def encode(self, lengths_m, device_ids):
        bounds, _, _ = self._rows(lengths_m, device_ids)
        frequency = self.repetition_hz(lengths_m, device_ids)
        unit = torch.stack(((lengths_m[:, 0]-bounds[:, 0])/(bounds[:, 1]-bounds[:, 0]),
                            (frequency/1e6-30)/10), -1)
        if not ((unit >= -1e-6) & (unit <= 1+1e-6)).all():
            raise ValueError('length labels violate device range or 30–40 MHz constraint')
        # Bounded labels at exact endpoints use a fixed logit floor, not peak normalization.
        return torch.logit(unit.clamp(1e-6, 1-1e-6))


class HybridPosterior(nn.Module):
    def __init__(self, decoder, model_type='edm', condition_dim=128, hidden_dim=128, sigma_data=.5):
        super().__init__()
        if model_type not in {'edm', 'rf'}:
            raise ValueError('model_type must be edm or rf')
        self.decoder, self.model_type = decoder, model_type
        self.encoder = DualDomainEncoder(condition_dim, hidden_dim, spectrum_origin_m=1563.5e-9)
        self.frequency_condition = nn.Linear(2, condition_dim, bias=False)
        self.classifier = nn.Linear(condition_dim, len(decoder.edf_bounds_m))
        self.device_embedding = nn.Embedding(len(decoder.edf_bounds_m), condition_dim)
        kwargs = dict(condition_dim=condition_dim, hidden_dim=hidden_dim, latent_dim=2)
        self.generator = ConditionalEDM(**kwargs, sigma_data=sigma_data) if model_type == 'edm' else ConditionalRectifiedFlow(**kwargs)

    def condition(self, batch):
        condition = self.encoder(time=batch['time'], spectrum=batch['spectrum'])
        frequency = batch.get('repetition_Hz')
        features = condition.new_zeros((len(condition), 2))
        if frequency is not None:
            frequency = torch.as_tensor(frequency, device=condition.device, dtype=condition.dtype)
            if frequency.shape != (len(condition),):
                raise ValueError('repetition_Hz must have one observed value per curve pair')
            present = torch.isfinite(frequency)
            if not (frequency[present] > 0).all():
                raise ValueError('observed repetition frequencies must be positive')
            features = torch.stack((torch.where(present, (frequency/1e6-35)/5, 0.), present.to(condition)), -1)
        return condition + self.frequency_condition(features)

    def class_logits(self, condition, allowed_mask=None):
        logits = self.classifier(condition)
        if allowed_mask is not None:
            if (allowed_mask.shape != logits.shape or allowed_mask.dtype != torch.bool
                    or not allowed_mask.any(-1).all()):
                raise ValueError('known-device mask must allow at least one complete tuple per observation')
            logits = logits.masked_fill(~allowed_mask, -torch.inf)
        return logits

    def training_loss(self, batch, allowed_mask=None):
        condition, ids = self.condition(batch), batch['device_ids']
        target = self.decoder.encode(batch['lengths_m'], ids).to(condition)
        logits = self.class_logits(condition, allowed_mask)
        if allowed_mask is not None and not allowed_mask.gather(1, ids[:, None]).all():
            raise ValueError('supervised device tuple contradicts known hardware')
        generation, clean = self.generator.training_loss_latent(target, condition+self.device_embedding(ids))
        return {'classification': F.cross_entropy(logits, ids), 'generation': generation}, self.decoder.decode(clean, ids)

    @torch.no_grad()
    def sample(self, batch, num_samples=50, num_steps=None, allowed_mask=None):
        if num_samples < 1:
            raise ValueError('positive candidate count required')
        condition = self.condition(batch)
        probabilities = self.class_logits(condition, allowed_mask).softmax(-1)
        ids = torch.multinomial(probabilities, num_samples, replacement=True)
        flat_ids = ids.flatten()
        conditional = condition.repeat_interleave(num_samples, 0) + self.device_embedding(flat_ids)
        steps = (18 if self.model_type == 'edm' else 8) if num_steps is None else num_steps
        latent = self.generator.sample_latent(conditional, 1, steps).squeeze(1)
        lengths = self.decoder.decode(latent, flat_ids)
        frequency = self.decoder.repetition_hz(lengths, flat_ids)
        return {'device_ids': ids, 'lengths_m': lengths.reshape(len(condition), num_samples, 2),
                'repetition_Hz': frequency.reshape(len(condition), num_samples)}
