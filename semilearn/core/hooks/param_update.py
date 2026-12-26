import torch

from .hook import Hook


class ParamUpdateHook(Hook):
    def param_update(self, algorithm, loss):
        # Model 1 supervises alignment, but Model 2 owns the shared parameters.
        # Both losses must use the same scale before gradients are accumulated.
        scaler = algorithm.loss_scaler
        scaler.scale(loss['model_1'] + loss['model_2']).backward()
        for optimizer in algorithm.optimizer.values():
            if algorithm.clip_grad > 0:
                scaler.unscale_(optimizer)
                params = (p for group in optimizer.param_groups for p in group['params'])
                torch.nn.utils.clip_grad_norm_(params, algorithm.clip_grad)
            scaler.step(optimizer)
        scaler.update()
        for scheduler in algorithm.scheduler.values():
            scheduler.step()
        for optimizer in algorithm.optimizer.values():
            optimizer.zero_grad()
