from torch import nn


class ConfigurableModule(nn.Module):
    def with_config(self, encoded_config):
        """Return a new module configured from the tensor a LoRA stores under the module's .config key (a uint8 JSON
        tensor for attention), without modifying this module."""
        raise NotImplementedError
