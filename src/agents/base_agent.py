from abc import ABC, abstractmethod

class BaseAgent(ABC):
    """
    Abstract Base Class enforcing modular interface across all 4 detection agents.
    """
    def __init__(self, name: str, config: dict):
        self.name = name
        self.config = config

    @abstractmethod
    def train(self, *args, **kwargs):
        pass

    @abstractmethod
    def predict(self, *args, **kwargs):
        pass

    @abstractmethod
    def save(self, filepath: str):
        pass

    @abstractmethod
    def load(self, filepath: str):
        pass
