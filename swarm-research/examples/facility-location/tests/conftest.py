import sys

sys.dont_write_bytecode = True  # the tests import the example's scripts by path; leave no __pycache__ beside them


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: takes more than about five seconds")
