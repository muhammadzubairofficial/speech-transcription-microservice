# src/utils.py
from loguru import logger
import time

def timed(name):
    def decorator(f):
        def wrapper(*args, **kwargs):
            t0 = time.time()
            res = f(*args, **kwargs)
            dt = (time.time() - t0) * 1000.0
            logger.debug(f"{name} took {dt:.1f}ms")
            return res
        return wrapper
    return decorator
