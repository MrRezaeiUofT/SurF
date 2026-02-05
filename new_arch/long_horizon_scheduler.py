import math
from typing import List

class LongHorizonScheduler():
    def __init__(self, split: List[float], restart_window: int):
        self.split = split
        self.restart_window = restart_window
        self.current_epoch = 0
        self.long_horizon_weight = 0.0 # increase this using cosine schedule from 0 to 1 over the course of restart_window epochs, then reset to 0 and repeat
    
    def step(self):
        self.current_epoch += 1
    
    def get_loss_weights(self) -> List[float]:
        if self.restart_window <= 0:
            return self.split
        else:
            # cosine schedule
            self.long_horizon_weight = 0.5 * (1 + math.cos(math.pi * (self.current_epoch % self.restart_window) / self.restart_window))
            weights = [self.long_horizon_weight * s for s in self.split]
            return weights
        
    def get_long_horizon_weight(self) -> float:
        return self.long_horizon_weight
    
    def get_split(self) -> List[float]:
        return self.split
        