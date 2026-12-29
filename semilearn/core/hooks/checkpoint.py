import os

from .hook import Hook


class CheckpointHook(Hook):
    def __init__(self):
        super().__init__()

    def after_train_step(self, algorithm):
        last = self.is_last_iter(algorithm)
        if self.every_n_iters(algorithm, algorithm.num_eval_iter) or last:
            if not algorithm.distributed or algorithm.rank % algorithm.ngpus_per_node == 0:
                save_path = os.path.join(algorithm.save_dir, algorithm.save_name)
                algorithm.save_model('latest_model.pth', save_path)
                if last:
                    algorithm.save_model('final_model.pth', save_path)
