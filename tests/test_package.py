import mnist


def test_package_has_version():
    assert isinstance(mnist.__version__, str)
    assert mnist.__version__.count(".") == 2
