#-----------------------------------------------------------------------------#
# ---- INSTALLED MODULES
#-----------------------------------------------------------------------------#
import pytest
from rustylab import special as rl
from scipy import special as sc

#-----------------------------------------------------------------------------#
# ---- CONFIGURATION
#-----------------------------------------------------------------------------#
abs_thresh = 1e-15
rel_thresh = 1e-12
looser_abs_thresh = 1e-12
looser_rel_thresh = 1e-6

#-----------------------------------------------------------------------------#
# ---- GAMMA(x)
#-----------------------------------------------------------------------------#
class Testgamma:
    def test_one(self):
        value = rl.gamma(0.001)
        assert value == pytest.approx(sc.gamma(0.001), abs=abs_thresh, rel=rel_thresh)

    def test_two(self):
        value = rl.gamma(0.01)
        assert value == pytest.approx(sc.gamma(0.01), abs=abs_thresh, rel=rel_thresh)

    def test_three(self):
        value = rl.gamma(0.1)
        assert value == pytest.approx(sc.gamma(0.1), abs=abs_thresh, rel=rel_thresh)

    def test_four(self):
        value = rl.gamma(0.5)
        assert value == pytest.approx(sc.gamma(0.5), abs=abs_thresh, rel=rel_thresh)

    def test_five(self):
        value = rl.gamma(1.0)
        assert value == pytest.approx(sc.gamma(1.0), abs=abs_thresh, rel=rel_thresh)

    def test_six(self):
        value = rl.gamma(1.5)
        assert value == pytest.approx(sc.gamma(1.5), abs=abs_thresh, rel=rel_thresh)

    def test_seven(self):
        value = rl.gamma(2.0)
        assert value == pytest.approx(sc.gamma(2.0), abs=abs_thresh, rel=rel_thresh)

    def test_eight(self):
        value = rl.gamma(3.75)
        assert value == pytest.approx(sc.gamma(3.75), abs=abs_thresh, rel=rel_thresh)

    def test_nine(self):
        value = rl.gamma(5.0)
        assert value == pytest.approx(sc.gamma(5.0), abs=abs_thresh, rel=rel_thresh)

    def test_ten(self):
        value = rl.gamma(10.0)
        assert value == pytest.approx(sc.gamma(10.0), abs=abs_thresh, rel=rel_thresh)

    def test_eleven(self):
        value = rl.gamma(20.0)
        assert value == pytest.approx(sc.gamma(20.0), abs=abs_thresh, rel=rel_thresh)

    def test_twelve(self):
        value = rl.gamma(50.0)
        assert value == pytest.approx(sc.gamma(50.0), abs=abs_thresh, rel=rel_thresh)

    def test_thirteen(self):
        value = rl.gamma(100.0)
        assert value == pytest.approx(sc.gamma(100.0), abs=abs_thresh, rel=rel_thresh)

#-----------------------------------------------------------------------------#
# ---- LGAMMA(x)
#-----------------------------------------------------------------------------#
class Testlgamma:
    def test_one(self):
        value = rl.lgamma(0.1)
        assert(value) == pytest.approx(sc.gammaln(0.1), abs=abs_thresh, rel=rel_thresh)

    def test_two(self):
        value = rl.lgamma(0.25)
        assert(value) == pytest.approx(sc.gammaln(0.25), abs=abs_thresh, rel=rel_thresh)

    def test_three(self):
        value = rl.lgamma(0.499)
        assert(value) == pytest.approx(sc.gammaln(0.499), abs=abs_thresh, rel=rel_thresh)

    def test_four(self):
        value = rl.lgamma(0.0001)
        assert(value) == pytest.approx(sc.gammaln(0.0001), abs=abs_thresh, rel=rel_thresh)

    def test_five(self):
        value = rl.lgamma(0.5)
        assert(value) == pytest.approx(sc.gammaln(0.5), abs=abs_thresh, rel=rel_thresh)

    def test_six(self):
        value = rl.lgamma(0.499999)
        assert(value) == pytest.approx(sc.gammaln(0.499999), abs=abs_thresh, rel=rel_thresh)

    def test_seven(self):
        value = rl.lgamma(0.500001)
        assert(value) == pytest.approx(sc.gammaln(0.500001), abs=abs_thresh, rel=rel_thresh)

    def test_eight(self):
        value = rl.lgamma(1.0)
        assert(value) == pytest.approx(sc.gammaln(1.0), abs=abs_thresh, rel=rel_thresh)

    def test_nine(self):
        value = rl.lgamma(2.0)
        assert(value) == pytest.approx(sc.gammaln(2.0), abs=abs_thresh, rel=rel_thresh)

    def test_ten(self):
        value = rl.lgamma(1.5)
        assert(value) == pytest.approx(sc.gammaln(1.5), abs=abs_thresh, rel=rel_thresh)

    def test_eleven(self):
        value = rl.lgamma(2.5)
        assert(value) == pytest.approx(sc.gammaln(2.5), abs=abs_thresh, rel=rel_thresh)

    def test_twelve(self):
        value = rl.lgamma(5.0)
        assert(value) == pytest.approx(sc.gammaln(5.0), abs=abs_thresh, rel=rel_thresh)

    def test_thirteen(self):
        value = rl.lgamma(7.5)
        assert(value) == pytest.approx(sc.gammaln(7.5), abs=abs_thresh, rel=rel_thresh)

    def test_fourteen(self):
        value = rl.lgamma(9.999)
        assert(value) == pytest.approx(sc.gammaln(9.999), abs=abs_thresh, rel=rel_thresh)

    def test_fifteen(self):
        value = rl.lgamma(10.0)
        assert(value) == pytest.approx(sc.gammaln(10.0), abs=abs_thresh, rel=rel_thresh)

    def test_sixteen(self):
        value = rl.lgamma(20.0)
        assert(value) == pytest.approx(sc.gammaln(20.0), abs=abs_thresh, rel=rel_thresh)

    def test_seventeen(self):
        value = rl.lgamma(50.0)
        assert(value) == pytest.approx(sc.gammaln(50.0), abs=abs_thresh, rel=rel_thresh)

    def test_eighteen(self):
        value = rl.lgamma(100.0)
        assert(value) == pytest.approx(sc.gammaln(100.0), abs=abs_thresh, rel=rel_thresh)

    def test_nineteen(self):
        value = rl.lgamma(1000.0)
        assert(value) == pytest.approx(sc.gammaln(1000.0), abs=abs_thresh, rel=rel_thresh)

    def test_twenty(self):
        value = rl.lgamma(1e4)
        assert(value) == pytest.approx(sc.gammaln(1e4), abs=abs_thresh, rel=rel_thresh)

    def test_twenty_one(self):
        value = rl.lgamma(1e6)
        assert(value) == pytest.approx(sc.gammaln(1e6), abs=abs_thresh, rel=rel_thresh)

#-----------------------------------------------------------------------------#
# ---- GAMMAINC(s, x, regularized)
#-----------------------------------------------------------------------------#
class Testgammainc_reg:
    def test_one(self):
        value = rl.gammainc(0.1, 0.5)
        assert(value) == pytest.approx(sc.gammainc(0.1, 0.5), abs = abs_thresh, rel = rel_thresh)
        
    def test_two(self):
        value = rl.gammainc(5, 1000)
        assert(value) == pytest.approx(sc.gammainc(5, 1000), abs = abs_thresh, rel = rel_thresh)
        
    def test_three(self):
        value = rl.gammainc(1.5, 2.5)
        assert(value) == pytest.approx(sc.gammainc(1.5, 2.5), abs = abs_thresh, rel = rel_thresh)

    def test_four(self):
        value = rl.gammainc(0.1, 1)
        assert(value) == pytest.approx(sc.gammainc(0.1, 1), abs = abs_thresh, rel = rel_thresh)

    def test_five(self):
        value = rl.gammainc(0.1, 0)
        assert(value) == pytest.approx(sc.gammainc(0.1, 0), abs = abs_thresh, rel = rel_thresh)

    def test_six(self):
        value = rl.gammainc(0.5, 0)
        assert(value) == pytest.approx(sc.gammainc(0.5, 0), abs = abs_thresh, rel = rel_thresh)

    def test_seven(self):
        value = rl.gammainc(1.0, 0)
        assert(value) == pytest.approx(sc.gammainc(1.0, 0), abs = abs_thresh, rel = rel_thresh)

    def test_eight(self):
        value = rl.gammainc(2.0, 1e-6)
        assert(value) == pytest.approx(sc.gammainc(2.0, 1e-6), abs = abs_thresh, rel = rel_thresh)

    def test_nine(self):
        value = rl.gammainc(5.0, 1e-6)
        assert(value) == pytest.approx(sc.gammainc(5.0, 1e-6), abs = abs_thresh, rel = rel_thresh)

    def test_ten(self):
        value = rl.gammainc(100, 100)
        assert(value) == pytest.approx(sc.gammainc(100, 100), abs = abs_thresh, rel = rel_thresh)

    def test_eleven(self):
        value = rl.gammainc(1000, 1000)
        assert(value) == pytest.approx(sc.gammainc(1000, 1000), abs = abs_thresh, rel = rel_thresh)

    def test_twelve(self):
        value = rl.gammainc(2.0, 1e6)
        assert(value) == pytest.approx(sc.gammainc(2.0, 1e6), abs = abs_thresh, rel = rel_thresh)

    def test_thirteen(self):
        value = rl.gammainc(5.0, 1e6)
        assert(value) == pytest.approx(sc.gammainc(5.0, 1e6), abs = abs_thresh, rel = rel_thresh)

    def test_fourteen(self):
        value = rl.gammainc(1.0, 1.0)
        assert(value) == pytest.approx(sc.gammainc(1.0, 1.0), abs = abs_thresh, rel = rel_thresh)

    def test_fifteen(self):
        value = rl.gammainc(1.0, 10.0)
        assert(value) == pytest.approx(sc.gammainc(1.0, 10.0), abs = abs_thresh, rel = rel_thresh)

class Testgammainc_nonreg:
    def test_one(self):
        value = rl.gammainc(0.1, 0.5, False)
        assert(value) == pytest.approx(sc.gammainc(0.1, 0.5) * sc.gamma(0.1), abs = abs_thresh, rel = rel_thresh)
        
    def test_two(self):
        value = rl.gammainc(5, 1000, False)
        assert(value) == pytest.approx(sc.gammainc(5, 1000) * sc.gamma(5), abs = abs_thresh, rel = rel_thresh)
        
    def test_three(self):
        value = rl.gammainc(1.5, 2.5, False)
        assert(value) == pytest.approx(sc.gammainc(1.5, 2.5) * sc.gamma(1.5), abs = abs_thresh, rel = rel_thresh)

    def test_four(self):
        value = rl.gammainc(0.1, 1, False)
        assert(value) == pytest.approx(sc.gammainc(0.1, 1)* sc.gamma(0.1), abs = abs_thresh, rel = rel_thresh)

    def test_five(self):
        value = rl.gammainc(0.1, 0, False)
        assert(value) == pytest.approx(sc.gammainc(0.1, 0)* sc.gamma(0.1), abs = abs_thresh, rel = rel_thresh)

    def test_six(self):
        value = rl.gammainc(0.5, 0, False)
        assert(value) == pytest.approx(sc.gammainc(0.5, 0)* sc.gamma(0.5), abs = abs_thresh, rel = rel_thresh)

    def test_seven(self):
        value = rl.gammainc(1.0, 0, False)
        assert(value) == pytest.approx(sc.gammainc(1.0, 0)* sc.gamma(1.0), abs = abs_thresh, rel = rel_thresh)

    def test_eight(self):
        value = rl.gammainc(2.0, 1e-6, False)
        assert(value) == pytest.approx(sc.gammainc(2.0, 1e-6)* sc.gamma(2.0), abs = abs_thresh, rel = rel_thresh)

    def test_nine(self):
        value = rl.gammainc(5.0, 1e-6, False)
        assert(value) == pytest.approx(sc.gammainc(5.0, 1e-6)* sc.gamma(5.0), abs = abs_thresh, rel = rel_thresh)

    def test_ten(self):
        value = rl.gammainc(100, 100, False)
        assert(value) == pytest.approx(sc.gammainc(100, 100)* sc.gamma(100), abs = abs_thresh, rel = rel_thresh)

    def test_eleven(self):
        value = rl.gammainc(1000, 1000, False)
        assert(value) == pytest.approx(sc.gammainc(1000, 1000)* sc.gamma(1000), abs = abs_thresh, rel = rel_thresh)

    def test_twelve(self):
        value = rl.gammainc(2.0, 1e6, False)
        assert(value) == pytest.approx(sc.gammainc(2.0, 1e6)* sc.gamma(2.0), abs = abs_thresh, rel = rel_thresh)

    def test_thirteen(self):
        value = rl.gammainc(5.0, 1e6, False)
        assert(value) == pytest.approx(sc.gammainc(5.0, 1e6)* sc.gamma(5.0), abs = abs_thresh, rel = rel_thresh)

    def test_fourteen(self):
        value = rl.gammainc(1.0, 1.0, False)
        assert(value) == pytest.approx(sc.gammainc(1.0, 1.0)* sc.gamma(1.0), abs = abs_thresh, rel = rel_thresh)

    def test_fifteen(self):
        value = rl.gammainc(1.0, 10.0, False)
        assert(value) == pytest.approx(sc.gammainc(1.0, 10.0)* sc.gamma(1.0), abs = abs_thresh, rel = rel_thresh)

#-----------------------------------------------------------------------------#
# ---- GAMMAINCC(s, x, regularized)
#-----------------------------------------------------------------------------#
class Testgammaincc_reg:
    def test_one(self):
        value = rl.gammaincc(0.1, 0.5)
        assert(value) == pytest.approx(sc.gammaincc(0.1, 0.5), abs = abs_thresh, rel = rel_thresh)
        
    def test_two(self):
        value = rl.gammaincc(5, 1000)
        assert(value) == pytest.approx(sc.gammaincc(5, 1000), abs = abs_thresh, rel = rel_thresh)
        
    def test_three(self):
        value = rl.gammaincc(1.5, 2.5)
        assert(value) == pytest.approx(sc.gammaincc(1.5, 2.5), abs = abs_thresh, rel = rel_thresh)

    def test_four(self):
        value = rl.gammaincc(0.1, 1)
        assert(value) == pytest.approx(sc.gammaincc(0.1, 1), abs = abs_thresh, rel = rel_thresh)

    def test_five(self):
        value = rl.gammaincc(0.1, 0)
        assert(value) == pytest.approx(sc.gammaincc(0.1, 0), abs = abs_thresh, rel = rel_thresh)

    def test_six(self):
        value = rl.gammaincc(0.5, 0)
        assert(value) == pytest.approx(sc.gammaincc(0.5, 0), abs = abs_thresh, rel = rel_thresh)

    def test_seven(self):
        value = rl.gammaincc(1.0, 0)
        assert(value) == pytest.approx(sc.gammaincc(1.0, 0), abs = abs_thresh, rel = rel_thresh)

    def test_eight(self):
        value = rl.gammaincc(2.0, 1e-6)
        assert(value) == pytest.approx(sc.gammaincc(2.0, 1e-6), abs = abs_thresh, rel = rel_thresh)

    def test_nine(self):
        value = rl.gammaincc(5.0, 1e-6)
        assert(value) == pytest.approx(sc.gammaincc(5.0, 1e-6), abs = abs_thresh, rel = rel_thresh)

    def test_ten(self):
        value = rl.gammaincc(100, 100)
        assert(value) == pytest.approx(sc.gammaincc(100, 100), abs = abs_thresh, rel = rel_thresh)

    def test_eleven(self):
        value = rl.gammaincc(1000, 1000)
        assert(value) == pytest.approx(sc.gammaincc(1000, 1000), abs = looser_abs_thresh, rel = looser_rel_thresh)

    def test_twelve(self):
        value = rl.gammaincc(2.0, 1e6)
        assert(value) == pytest.approx(sc.gammaincc(2.0, 1e6), abs = abs_thresh, rel = rel_thresh)

    def test_thirteen(self):
        value = rl.gammaincc(5.0, 1e6)
        assert(value) == pytest.approx(sc.gammaincc(5.0, 1e6), abs = abs_thresh, rel = rel_thresh)

    def test_fourteen(self):
        value = rl.gammaincc(1.0, 1.0)
        assert(value) == pytest.approx(sc.gammaincc(1.0, 1.0), abs = abs_thresh, rel = rel_thresh)

    def test_fifteen(self):
        value = rl.gammaincc(1.0, 10.0)
        assert(value) == pytest.approx(sc.gammaincc(1.0, 10.0), abs = abs_thresh, rel = rel_thresh)

class Testgammaincc_nonreg:
    def test_one(self):
        value = rl.gammaincc(0.1, 0.5, False)
        assert(value) == pytest.approx(sc.gammaincc(0.1, 0.5) * sc.gamma(0.1), abs = abs_thresh, rel = rel_thresh)
        
    def test_two(self):
        value = rl.gammaincc(5, 1000, False)
        assert(value) == pytest.approx(sc.gammaincc(5, 1000) * sc.gamma(5), abs = abs_thresh, rel = rel_thresh)
        
    def test_three(self):
        value = rl.gammaincc(1.5, 2.5, False)
        assert(value) == pytest.approx(sc.gammaincc(1.5, 2.5) * sc.gamma(1.5), abs = abs_thresh, rel = rel_thresh)

    def test_four(self):
        value = rl.gammaincc(0.1, 1, False)
        assert(value) == pytest.approx(sc.gammaincc(0.1, 1)* sc.gamma(0.1), abs = abs_thresh, rel = rel_thresh)

    def test_five(self):
        value = rl.gammaincc(0.1, 0, False)
        assert(value) == pytest.approx(sc.gammaincc(0.1, 0)* sc.gamma(0.1), abs = abs_thresh, rel = rel_thresh)

    def test_six(self):
        value = rl.gammaincc(0.5, 0, False)
        assert(value) == pytest.approx(sc.gammaincc(0.5, 0)* sc.gamma(0.5), abs = abs_thresh, rel = rel_thresh)

    def test_seven(self):
        value = rl.gammaincc(1.0, 0, False)
        assert(value) == pytest.approx(sc.gammaincc(1.0, 0)* sc.gamma(1.0), abs = abs_thresh, rel = rel_thresh)

    def test_eight(self):
        value = rl.gammaincc(2.0, 1e-6, False)
        assert(value) == pytest.approx(sc.gammaincc(2.0, 1e-6)* sc.gamma(2.0), abs = abs_thresh, rel = rel_thresh)

    def test_nine(self):
        value = rl.gammaincc(5.0, 1e-6, False)
        assert(value) == pytest.approx(sc.gammaincc(5.0, 1e-6)* sc.gamma(5.0), abs = abs_thresh, rel = rel_thresh)

    def test_ten(self):
        value = rl.gammaincc(100, 100, False)
        assert(value) == pytest.approx(sc.gammaincc(100, 100)* sc.gamma(100), abs = abs_thresh, rel = rel_thresh)

    def test_eleven(self):
        value = rl.gammaincc(1000, 1000, False)
        assert(value) == pytest.approx(sc.gammaincc(1000, 1000)* sc.gamma(1000), abs = abs_thresh, rel = rel_thresh)

    def test_twelve(self):
        value = rl.gammaincc(2.0, 1e6, False)
        assert(value) == pytest.approx(sc.gammaincc(2.0, 1e6)* sc.gamma(2.0), abs = abs_thresh, rel = rel_thresh)

    def test_thirteen(self):
        value = rl.gammaincc(5.0, 1e6, False)
        assert(value) == pytest.approx(sc.gammaincc(5.0, 1e6)* sc.gamma(5.0), abs = abs_thresh, rel = rel_thresh)

    def test_fourteen(self):
        value = rl.gammaincc(1.0, 1.0, False)
        assert(value) == pytest.approx(sc.gammaincc(1.0, 1.0)* sc.gamma(1.0), abs = abs_thresh, rel = rel_thresh)

    def test_fifteen(self):
        value = rl.gammaincc(1.0, 10.0, False)
        assert(value) == pytest.approx(sc.gammaincc(1.0, 10.0)* sc.gamma(1.0), abs = abs_thresh, rel = rel_thresh)

#-----------------------------------------------------------------------------#
# ---- BETA(a, b)
#-----------------------------------------------------------------------------#
class Testbeta:
    def test_one(self):
        value = rl.beta(2.0, 3.0)
        assert value == pytest.approx(sc.beta(2.0, 3.0), abs=abs_thresh, rel=rel_thresh)

    def test_two(self):
        value = rl.beta(0.5, 0.5)
        assert value == pytest.approx(sc.beta(0.5, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_three(self):
        value = rl.beta(1.0, 1.0)
        assert value == pytest.approx(sc.beta(1.0, 1.0), abs=abs_thresh, rel=rel_thresh)

    def test_four(self):
        value = rl.beta(0.0001, 0.0001)
        assert value == pytest.approx(sc.beta(0.0001, 0.0001), abs=abs_thresh, rel=rel_thresh)

    def test_five(self):
        value = rl.beta(1000.0, 1000.0)
        assert value == pytest.approx(sc.beta(1000.0, 1000.0), abs=abs_thresh, rel=rel_thresh)

    def test_six(self):
        value = rl.beta(0.1, 1000.0)
        assert value == pytest.approx(sc.beta(0.1, 1000.0), abs=abs_thresh, rel=rel_thresh)

    def test_seven(self):
        value = rl.beta(1000.0, 0.1)
        assert value == pytest.approx(sc.beta(1000.0, 0.1), abs=abs_thresh, rel=rel_thresh)

    def test_eight(self):
        value = rl.beta(0.000001, 0.000001)
        assert value == pytest.approx(sc.beta(0.000001, 0.000001), abs=abs_thresh, rel=rel_thresh)

    def test_nine(self):
        value = rl.beta(1e6, 1e6)
        assert value == pytest.approx(sc.beta(1e6, 1e6), abs=abs_thresh, rel=rel_thresh)

#-----------------------------------------------------------------------------#
# ---- BETAINC(a, b, x, regularized)
#-----------------------------------------------------------------------------#
class Testbetainc_reg:
    def test_one(self):
        value = rl.betainc(1.0, 1.0, 0.0)
        assert value == pytest.approx(sc.betainc(1.0, 1.0, 0.0), abs=abs_thresh, rel=rel_thresh)

    def test_two(self):
        value = rl.betainc(1.0, 1.0, 1.0)
        assert value == pytest.approx(sc.betainc(1.0, 1.0, 1.0), abs=abs_thresh, rel=rel_thresh)

    def test_three(self):
        value = rl.betainc(0.5, 0.5, 0.5)
        assert value == pytest.approx(sc.betainc(0.5, 0.5, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_four(self):
        value = rl.betainc(1e-6, 1e-6, 0.5)
        assert value == pytest.approx(sc.betainc(1e-6, 1e-6, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_five(self):
        value = rl.betainc(1e6, 1e6, 0.5)
        assert value == pytest.approx(sc.betainc(1e6, 1e6, 0.5), abs=looser_abs_thresh, rel=looser_rel_thresh)

    def test_six(self):
        value = rl.betainc(2.0, 3.0, 0.5)
        assert value == pytest.approx(sc.betainc(2.0, 3.0, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_seven(self):
        value = rl.betainc(5.0, 2.0, 0.3)
        assert value == pytest.approx(sc.betainc(5.0, 2.0, 0.3), abs=abs_thresh, rel=rel_thresh)

    def test_eight(self):
        value = rl.betainc(3.0, 3.0, 0.7)
        assert value == pytest.approx(sc.betainc(3.0, 3.0, 0.7), abs=abs_thresh, rel=rel_thresh)

    def test_nine(self):
        value = rl.betainc(0.1, 0.1, 0.9)
        assert value == pytest.approx(sc.betainc(0.1, 0.1, 0.9), abs=abs_thresh, rel=rel_thresh)

    def test_ten(self):
        value = rl.betainc(10.0, 20.0, 0.99)
        assert value == pytest.approx(sc.betainc(10.0, 20.0, 0.99), abs=abs_thresh, rel=rel_thresh)

    def test_eleven(self):
        value = rl.betainc(20.0, 10.0, 0.01)
        assert value == pytest.approx(sc.betainc(20.0, 10.0, 0.01), abs=abs_thresh, rel=rel_thresh)

    def test_twelve(self):
        value = rl.betainc(0.01, 0.01, 0.5)
        assert value == pytest.approx(sc.betainc(0.01, 0.01, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_thirteen(self):
        value = rl.betainc(100.0, 100.0, 0.5)
        assert value == pytest.approx(sc.betainc(100.0, 100.0, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_fourteen(self):
        value = rl.betainc(0.5, 100.0, 0.99)
        assert value == pytest.approx(sc.betainc(0.5, 100.0, 0.99), abs=abs_thresh, rel=rel_thresh)

    def test_fifteen(self):
        value = rl.betainc(100.0, 0.5, 0.01)
        assert value == pytest.approx(sc.betainc(100.0, 0.5, 0.01), abs=abs_thresh, rel=rel_thresh)

class Testbetainc_nonreg:
    def test_one(self):
        value = rl.betainc(1.0, 1.0, 0.0, False)
        assert value == pytest.approx(sc.beta(1.0, 1.0) * sc.betainc(1.0, 1.0, 0.0), abs=abs_thresh, rel=rel_thresh)

    def test_two(self):
        value = rl.betainc(1.0, 1.0, 1.0, False)
        assert value == pytest.approx(sc.beta(1.0, 1.0) * sc.betainc(1.0, 1.0, 1.0), abs=abs_thresh, rel=rel_thresh)

    def test_three(self):
        value = rl.betainc(0.5, 0.5, 0.5, False)
        assert value == pytest.approx(sc.beta(0.5, 0.5) * sc.betainc(0.5, 0.5, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_four(self):
        value = rl.betainc(1e-6, 1e-6, 0.5, False)
        assert value == pytest.approx(sc.beta(1e-6, 1e-6) * sc.betainc(1e-6, 1e-6, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_five(self):
        value = rl.betainc(1e6, 1e6, 0.5, False)
        assert value == pytest.approx(sc.beta(1e6, 1e6) * sc.betainc(1e6, 1e6, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_six(self):
        value = rl.betainc(2.0, 3.0, 0.5, False)
        assert value == pytest.approx(sc.beta(2.0, 3.0) * sc.betainc(2.0, 3.0, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_seven(self):
        value = rl.betainc(5.0, 2.0, 0.3, False)
        assert value == pytest.approx(sc.beta(5.0, 2.0) * sc.betainc(5.0, 2.0, 0.3), abs=abs_thresh, rel=rel_thresh)

    def test_eight(self):
        value = rl.betainc(3.0, 3.0, 0.7, False)
        assert value == pytest.approx(sc.beta(3.0, 3.0) * sc.betainc(3.0, 3.0, 0.7), abs=abs_thresh, rel=rel_thresh)

    def test_nine(self):
        value = rl.betainc(0.1, 0.1, 0.9, False)
        assert value == pytest.approx(sc.beta(0.1, 0.1) * sc.betainc(0.1, 0.1, 0.9), abs=abs_thresh, rel=rel_thresh)

    def test_ten(self):
        value = rl.betainc(10.0, 20.0, 0.99, False)
        assert value == pytest.approx(sc.beta(10.0, 20.0) * sc.betainc(10.0, 20.0, 0.99), abs=abs_thresh, rel=rel_thresh)

    def test_eleven(self):
        value = rl.betainc(20.0, 10.0, 0.01, False)
        assert value == pytest.approx(sc.beta(20.0, 10.0) * sc.betainc(20.0, 10.0, 0.01), abs=abs_thresh, rel=rel_thresh)

    def test_twelve(self):
        value = rl.betainc(0.01, 0.01, 0.5, False)
        assert value == pytest.approx(sc.beta(0.01, 0.01) * sc.betainc(0.01, 0.01, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_thirteen(self):
        value = rl.betainc(100.0, 100.0, 0.5, False)
        assert value == pytest.approx(sc.beta(100.0, 100.0) * sc.betainc(100.0, 100.0, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_fourteen(self):
        value = rl.betainc(0.5, 100.0, 0.99, False)
        assert value == pytest.approx(sc.beta(0.5, 100.0) * sc.betainc(0.5, 100.0, 0.99), abs=abs_thresh, rel=rel_thresh)

    def test_fifteen(self):
        value = rl.betainc(100.0, 0.5, 0.01, False)
        assert value == pytest.approx(sc.beta(100.0, 0.5) * sc.betainc(100.0, 0.5, 0.01), abs=abs_thresh, rel=rel_thresh)

#-----------------------------------------------------------------------------#
# ---- FACTORIAL(n)
#-----------------------------------------------------------------------------#
class Testfactorial:
    def test_one(self):
        value = rl.factorial(0)
        assert(value) == pytest.approx(sc.factorial(0), abs=abs_thresh, rel=rel_thresh)

    def test_two(self):
        value = rl.factorial(1)
        assert(value) == pytest.approx(sc.factorial(1), abs=abs_thresh, rel=rel_thresh)

    def test_three(self):
        value = rl.factorial(5)
        assert(value) == pytest.approx(sc.factorial(5), abs=abs_thresh, rel=rel_thresh)

    def test_four(self):
        value = rl.factorial(10)
        assert(value) == pytest.approx(sc.factorial(10), abs=abs_thresh, rel=rel_thresh)

    def test_five(self):
        value = rl.factorial(20)
        assert(value) == pytest.approx(sc.factorial(20), abs=abs_thresh, rel=rel_thresh)

    def test_six(self):
        value = rl.factorial(50)
        assert(value) == pytest.approx(sc.factorial(50), abs=abs_thresh, rel=rel_thresh)

    def test_seven(self):
        value = rl.factorial(100)
        assert(value) == pytest.approx(sc.factorial(100), abs=abs_thresh, rel=rel_thresh)

    def test_eight(self):
        value = rl.factorial(170)
        assert(value) == pytest.approx(sc.factorial(170), abs=abs_thresh, rel=rel_thresh)