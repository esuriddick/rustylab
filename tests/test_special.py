#-----------------------------------------------------------------------------#
# ---- NATIVE MODULES
#-----------------------------------------------------------------------------#


#-----------------------------------------------------------------------------#
# ---- INSTALLED MODULES
#-----------------------------------------------------------------------------#
import pytest
from rustylab import special

#-----------------------------------------------------------------------------#
# ---- LGAMMA(x)
#-----------------------------------------------------------------------------#
# Test values taken from WolframAlpha (rounded to 16 digits)
class Testlgamma:
    def test_one(self):
        value = special.lgamma(0.2)
        assert(value) == pytest.approx(1.5240638224307845, abs = 1e-12, rel = 1e-6)
        
    def test_two(self):
        value = special.lgamma(20)
        assert(value) == pytest.approx(39.339884187199495, abs = 1e-12, rel = 1e-6)
        
    def test_three(self):
        value = special.lgamma(30)
        assert(value) == pytest.approx(71.25703896716801, abs = 1e-12, rel = 1e-6)

#-----------------------------------------------------------------------------#
# ---- FACTORIAL(n)
#-----------------------------------------------------------------------------#
# Test values taken from WolframAlpha
class Testfactorial:
    def test_one(self):
        value = int(special.factorial(10))
        assert(value) == pytest.approx(3628800, abs = 1e-12, rel = 1e-6)
        
    def test_two(self):
        value = int(special.factorial(30))
        assert(value) == pytest.approx(265252859812191058636308480000000, abs = 1e-12, rel = 1e-6)
        
    def test_three(self):
        value = int(special.factorial(5))
        assert(value) == pytest.approx(120, abs = 1e-12, rel = 1e-6)