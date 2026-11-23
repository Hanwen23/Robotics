from importlib.metadata import version

from .renderer import Renderer
from .sensor import Sensor, get_digit_config_path

__version__ = version("tacto")
