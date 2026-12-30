import sys

if sys.version_info < (3, 10):
	def __recon_placeholder(*args, **kwargs):
		raise RuntimeError(
			"mocokit requires Python >= 3.10. Detected Python {}.{}. "
			"Please run your code/tests with a Python 3.10+ interpreter.".format(
				sys.version_info.major, sys.version_info.minor
			)
		)

	Recon = __recon_placeholder
else:
	def __getattr__(name):
		# the 3D pipeline (torch, sigpy) is imported on first use, so the EPI module runs without it
		if name == "Recon":
			from .recon import Recon  # type: ignore
			return Recon
		raise AttributeError(name)
	

__all__ = ["Recon"]
__version__ = "0.3.0"
