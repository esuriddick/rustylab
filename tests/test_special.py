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
    def test_01(self):
        value = rl.gamma(0.001)
        assert value == pytest.approx(sc.gamma(0.001), abs=abs_thresh, rel=rel_thresh)

    def test_02(self):
        value = rl.gamma(0.01)
        assert value == pytest.approx(sc.gamma(0.01), abs=abs_thresh, rel=rel_thresh)

    def test_03(self):
        value = rl.gamma(0.1)
        assert value == pytest.approx(sc.gamma(0.1), abs=abs_thresh, rel=rel_thresh)

    def test_04(self):
        value = rl.gamma(0.5)
        assert value == pytest.approx(sc.gamma(0.5), abs=abs_thresh, rel=rel_thresh)

    def test_05(self):
        value = rl.gamma(1.0)
        assert value == pytest.approx(sc.gamma(1.0), abs=abs_thresh, rel=rel_thresh)

    def test_06(self):
        value = rl.gamma(1.5)
        assert value == pytest.approx(sc.gamma(1.5), abs=abs_thresh, rel=rel_thresh)

    def test_07(self):
        value = rl.gamma(2.0)
        assert value == pytest.approx(sc.gamma(2.0), abs=abs_thresh, rel=rel_thresh)

    def test_08(self):
        value = rl.gamma(3.75)
        assert value == pytest.approx(sc.gamma(3.75), abs=abs_thresh, rel=rel_thresh)

    def test_09(self):
        value = rl.gamma(5.0)
        assert value == pytest.approx(sc.gamma(5.0), abs=abs_thresh, rel=rel_thresh)

    def test_10(self):
        value = rl.gamma(10.0)
        assert value == pytest.approx(sc.gamma(10.0), abs=abs_thresh, rel=rel_thresh)

    def test_11(self):
        value = rl.gamma(20.0)
        assert value == pytest.approx(sc.gamma(20.0), abs=abs_thresh, rel=rel_thresh)

    def test_12(self):
        value = rl.gamma(50.0)
        assert value == pytest.approx(sc.gamma(50.0), abs=abs_thresh, rel=rel_thresh)

    def test_13(self):
        value = rl.gamma(100.0)
        assert value == pytest.approx(sc.gamma(100.0), abs=abs_thresh, rel=rel_thresh)

#-----------------------------------------------------------------------------#
# ---- LGAMMA(x)
#-----------------------------------------------------------------------------#
class Testlgamma:
    def test_01(self):
        value = rl.lgamma(0.1)
        assert(value) == pytest.approx(sc.gammaln(0.1), abs=abs_thresh, rel=rel_thresh)

    def test_02(self):
        value = rl.lgamma(0.25)
        assert(value) == pytest.approx(sc.gammaln(0.25), abs=abs_thresh, rel=rel_thresh)

    def test_03(self):
        value = rl.lgamma(0.499)
        assert(value) == pytest.approx(sc.gammaln(0.499), abs=abs_thresh, rel=rel_thresh)

    def test_04(self):
        value = rl.lgamma(0.0001)
        assert(value) == pytest.approx(sc.gammaln(0.0001), abs=abs_thresh, rel=rel_thresh)

    def test_05(self):
        value = rl.lgamma(0.5)
        assert(value) == pytest.approx(sc.gammaln(0.5), abs=abs_thresh, rel=rel_thresh)

    def test_06(self):
        value = rl.lgamma(0.499999)
        assert(value) == pytest.approx(sc.gammaln(0.499999), abs=abs_thresh, rel=rel_thresh)

    def test_07(self):
        value = rl.lgamma(0.500001)
        assert(value) == pytest.approx(sc.gammaln(0.500001), abs=abs_thresh, rel=rel_thresh)

    def test_08(self):
        value = rl.lgamma(1.0)
        assert(value) == pytest.approx(sc.gammaln(1.0), abs=abs_thresh, rel=rel_thresh)

    def test_09(self):
        value = rl.lgamma(2.0)
        assert(value) == pytest.approx(sc.gammaln(2.0), abs=abs_thresh, rel=rel_thresh)

    def test_10(self):
        value = rl.lgamma(1.5)
        assert(value) == pytest.approx(sc.gammaln(1.5), abs=abs_thresh, rel=rel_thresh)

    def test_11(self):
        value = rl.lgamma(2.5)
        assert(value) == pytest.approx(sc.gammaln(2.5), abs=abs_thresh, rel=rel_thresh)

    def test_12(self):
        value = rl.lgamma(5.0)
        assert(value) == pytest.approx(sc.gammaln(5.0), abs=abs_thresh, rel=rel_thresh)

    def test_13(self):
        value = rl.lgamma(7.5)
        assert(value) == pytest.approx(sc.gammaln(7.5), abs=abs_thresh, rel=rel_thresh)

    def test_14(self):
        value = rl.lgamma(9.999)
        assert(value) == pytest.approx(sc.gammaln(9.999), abs=abs_thresh, rel=rel_thresh)

    def test_15(self):
        value = rl.lgamma(10.0)
        assert(value) == pytest.approx(sc.gammaln(10.0), abs=abs_thresh, rel=rel_thresh)

    def test_16(self):
        value = rl.lgamma(20.0)
        assert(value) == pytest.approx(sc.gammaln(20.0), abs=abs_thresh, rel=rel_thresh)

    def test_17(self):
        value = rl.lgamma(50.0)
        assert(value) == pytest.approx(sc.gammaln(50.0), abs=abs_thresh, rel=rel_thresh)

    def test_18(self):
        value = rl.lgamma(100.0)
        assert(value) == pytest.approx(sc.gammaln(100.0), abs=abs_thresh, rel=rel_thresh)

    def test_19(self):
        value = rl.lgamma(1000.0)
        assert(value) == pytest.approx(sc.gammaln(1000.0), abs=abs_thresh, rel=rel_thresh)

    def test_20(self):
        value = rl.lgamma(1e4)
        assert(value) == pytest.approx(sc.gammaln(1e4), abs=abs_thresh, rel=rel_thresh)

    def test_21(self):
        value = rl.lgamma(1e6)
        assert(value) == pytest.approx(sc.gammaln(1e6), abs=abs_thresh, rel=rel_thresh)

#-----------------------------------------------------------------------------#
# ---- GAMMAINC(s, x, regularized)
#-----------------------------------------------------------------------------#
class Testgammainc_reg:
    def test_01(self):
        value = rl.gammainc(0.1, 0.5)
        assert(value) == pytest.approx(sc.gammainc(0.1, 0.5), abs=abs_thresh, rel=rel_thresh)
        
    def test_02(self):
        value = rl.gammainc(5, 1000)
        assert(value) == pytest.approx(sc.gammainc(5, 1000), abs=abs_thresh, rel=rel_thresh)
        
    def test_03(self):
        value = rl.gammainc(1.5, 2.5)
        assert(value) == pytest.approx(sc.gammainc(1.5, 2.5), abs=abs_thresh, rel=rel_thresh)

    def test_04(self):
        value = rl.gammainc(0.1, 1)
        assert(value) == pytest.approx(sc.gammainc(0.1, 1), abs=abs_thresh, rel=rel_thresh)

    def test_05(self):
        value = rl.gammainc(0.1, 0)
        assert(value) == pytest.approx(sc.gammainc(0.1, 0), abs=abs_thresh, rel=rel_thresh)

    def test_06(self):
        value = rl.gammainc(0.5, 0)
        assert(value) == pytest.approx(sc.gammainc(0.5, 0), abs=abs_thresh, rel=rel_thresh)

    def test_07(self):
        value = rl.gammainc(1.0, 0)
        assert(value) == pytest.approx(sc.gammainc(1.0, 0), abs=abs_thresh, rel=rel_thresh)

    def test_08(self):
        value = rl.gammainc(2.0, 1e-6)
        assert(value) == pytest.approx(sc.gammainc(2.0, 1e-6), abs=abs_thresh, rel=rel_thresh)

    def test_09(self):
        value = rl.gammainc(5.0, 1e-6)
        assert(value) == pytest.approx(sc.gammainc(5.0, 1e-6), abs=abs_thresh, rel=rel_thresh)

    def test_10(self):
        value = rl.gammainc(100, 100)
        assert(value) == pytest.approx(sc.gammainc(100, 100), abs=abs_thresh, rel=rel_thresh)

    def test_11(self):
        value = rl.gammainc(1000, 1000)
        assert(value) == pytest.approx(sc.gammainc(1000, 1000), abs=abs_thresh, rel=rel_thresh)

    def test_12(self):
        value = rl.gammainc(2.0, 1e6)
        assert(value) == pytest.approx(sc.gammainc(2.0, 1e6), abs=abs_thresh, rel=rel_thresh)

    def test_13(self):
        value = rl.gammainc(5.0, 1e6)
        assert(value) == pytest.approx(sc.gammainc(5.0, 1e6), abs=abs_thresh, rel=rel_thresh)

    def test_14(self):
        value = rl.gammainc(1.0, 1.0)
        assert(value) == pytest.approx(sc.gammainc(1.0, 1.0), abs=abs_thresh, rel=rel_thresh)

    def test_15(self):
        value = rl.gammainc(1.0, 10.0)
        assert(value) == pytest.approx(sc.gammainc(1.0, 10.0), abs=abs_thresh, rel=rel_thresh)

class Testgammainc_nonreg:
    def test_01(self):
        value = rl.gammainc(0.1, 0.5, False)
        assert(value) == pytest.approx(sc.gammainc(0.1, 0.5) * sc.gamma(0.1), abs=abs_thresh, rel=rel_thresh)
        
    def test_02(self):
        value = rl.gammainc(5, 1000, False)
        assert(value) == pytest.approx(sc.gammainc(5, 1000) * sc.gamma(5), abs=abs_thresh, rel=rel_thresh)
        
    def test_03(self):
        value = rl.gammainc(1.5, 2.5, False)
        assert(value) == pytest.approx(sc.gammainc(1.5, 2.5) * sc.gamma(1.5), abs=abs_thresh, rel=rel_thresh)

    def test_04(self):
        value = rl.gammainc(0.1, 1, False)
        assert(value) == pytest.approx(sc.gammainc(0.1, 1) * sc.gamma(0.1), abs=abs_thresh, rel=rel_thresh)

    def test_05(self):
        value = rl.gammainc(0.1, 0, False)
        assert(value) == pytest.approx(sc.gammainc(0.1, 0) * sc.gamma(0.1), abs=abs_thresh, rel=rel_thresh)

    def test_06(self):
        value = rl.gammainc(0.5, 0, False)
        assert(value) == pytest.approx(sc.gammainc(0.5, 0) * sc.gamma(0.5), abs=abs_thresh, rel=rel_thresh)

    def test_07(self):
        value = rl.gammainc(1.0, 0, False)
        assert(value) == pytest.approx(sc.gammainc(1.0, 0) * sc.gamma(1.0), abs=abs_thresh, rel=rel_thresh)

    def test_08(self):
        value = rl.gammainc(2.0, 1e-6, False)
        assert(value) == pytest.approx(sc.gammainc(2.0, 1e-6) * sc.gamma(2.0), abs=abs_thresh, rel=rel_thresh)

    def test_09(self):
        value = rl.gammainc(5.0, 1e-6, False)
        assert(value) == pytest.approx(sc.gammainc(5.0, 1e-6) * sc.gamma(5.0), abs=abs_thresh, rel=rel_thresh)

    def test_10(self):
        value = rl.gammainc(100, 100, False)
        assert(value) == pytest.approx(sc.gammainc(100, 100) * sc.gamma(100), abs=abs_thresh, rel=rel_thresh)

    def test_11(self):
        value = rl.gammainc(1000, 1000, False)
        assert(value) == pytest.approx(sc.gammainc(1000, 1000) * sc.gamma(1000), abs=abs_thresh, rel=rel_thresh)

    def test_12(self):
        value = rl.gammainc(2.0, 1e6, False)
        assert(value) == pytest.approx(sc.gammainc(2.0, 1e6) * sc.gamma(2.0), abs=abs_thresh, rel=rel_thresh)

    def test_13(self):
        value = rl.gammainc(5.0, 1e6, False)
        assert(value) == pytest.approx(sc.gammainc(5.0, 1e6) * sc.gamma(5.0), abs=abs_thresh, rel=rel_thresh)

    def test_14(self):
        value = rl.gammainc(1.0, 1.0, False)
        assert(value) == pytest.approx(sc.gammainc(1.0, 1.0) * sc.gamma(1.0), abs=abs_thresh, rel=rel_thresh)

    def test_15(self):
        value = rl.gammainc(1.0, 10.0, False)
        assert(value) == pytest.approx(sc.gammainc(1.0, 10.0) * sc.gamma(1.0), abs=abs_thresh, rel=rel_thresh)

#-----------------------------------------------------------------------------#
# ---- GAMMAINCC(s, x, regularized)
#-----------------------------------------------------------------------------#
class Testgammaincc_reg:
    def test_01(self):
        value = rl.gammaincc(0.1, 0.5)
        assert(value) == pytest.approx(sc.gammaincc(0.1, 0.5), abs=abs_thresh, rel=rel_thresh)
        
    def test_02(self):
        value = rl.gammaincc(5, 1000)
        assert(value) == pytest.approx(sc.gammaincc(5, 1000), abs=abs_thresh, rel=rel_thresh)
        
    def test_03(self):
        value = rl.gammaincc(1.5, 2.5)
        assert(value) == pytest.approx(sc.gammaincc(1.5, 2.5), abs=abs_thresh, rel=rel_thresh)

    def test_04(self):
        value = rl.gammaincc(0.1, 1)
        assert(value) == pytest.approx(sc.gammaincc(0.1, 1), abs=abs_thresh, rel=rel_thresh)

    def test_05(self):
        value = rl.gammaincc(0.1, 0)
        assert(value) == pytest.approx(sc.gammaincc(0.1, 0), abs=abs_thresh, rel=rel_thresh)

    def test_06(self):
        value = rl.gammaincc(0.5, 0)
        assert(value) == pytest.approx(sc.gammaincc(0.5, 0), abs=abs_thresh, rel=rel_thresh)

    def test_07(self):
        value = rl.gammaincc(1.0, 0)
        assert(value) == pytest.approx(sc.gammaincc(1.0, 0), abs=abs_thresh, rel=rel_thresh)

    def test_08(self):
        value = rl.gammaincc(2.0, 1e-6)
        assert(value) == pytest.approx(sc.gammaincc(2.0, 1e-6), abs=abs_thresh, rel=rel_thresh)

    def test_09(self):
        value = rl.gammaincc(5.0, 1e-6)
        assert(value) == pytest.approx(sc.gammaincc(5.0, 1e-6), abs=abs_thresh, rel=rel_thresh)

    def test_10(self):
        value = rl.gammaincc(100, 100)
        assert(value) == pytest.approx(sc.gammaincc(100, 100), abs=abs_thresh, rel=rel_thresh)

    def test_11(self):
        value = rl.gammaincc(1000, 1000)
        assert(value) == pytest.approx(sc.gammaincc(1000, 1000), abs=abs_thresh, rel=rel_thresh)

    def test_12(self):
        value = rl.gammaincc(2.0, 1e6)
        assert(value) == pytest.approx(sc.gammaincc(2.0, 1e6), abs=abs_thresh, rel=rel_thresh)

    def test_13(self):
        value = rl.gammaincc(5.0, 1e6)
        assert(value) == pytest.approx(sc.gammaincc(5.0, 1e6), abs=abs_thresh, rel=rel_thresh)

    def test_14(self):
        value = rl.gammaincc(1.0, 1.0)
        assert(value) == pytest.approx(sc.gammaincc(1.0, 1.0), abs=abs_thresh, rel=rel_thresh)

    def test_15(self):
        value = rl.gammaincc(1.0, 10.0)
        assert(value) == pytest.approx(sc.gammaincc(1.0, 10.0), abs=abs_thresh, rel=rel_thresh)

class Testgammaincc_nonreg:
    def test_01(self):
        value = rl.gammaincc(0.1, 0.5, False)
        assert(value) == pytest.approx(sc.gammaincc(0.1, 0.5) * sc.gamma(0.1), abs=abs_thresh, rel=rel_thresh)
        
    def test_02(self):
        value = rl.gammaincc(5, 1000, False)
        assert(value) == pytest.approx(sc.gammaincc(5, 1000) * sc.gamma(5), abs=abs_thresh, rel=rel_thresh)
        
    def test_03(self):
        value = rl.gammaincc(1.5, 2.5, False)
        assert(value) == pytest.approx(sc.gammaincc(1.5, 2.5) * sc.gamma(1.5), abs=abs_thresh, rel=rel_thresh)

    def test_04(self):
        value = rl.gammaincc(0.1, 1, False)
        assert(value) == pytest.approx(sc.gammaincc(0.1, 1) * sc.gamma(0.1), abs=abs_thresh, rel=rel_thresh)

    def test_05(self):
        value = rl.gammaincc(0.1, 0, False)
        assert(value) == pytest.approx(sc.gammaincc(0.1, 0) * sc.gamma(0.1), abs=abs_thresh, rel=rel_thresh)

    def test_06(self):
        value = rl.gammaincc(0.5, 0, False)
        assert(value) == pytest.approx(sc.gammaincc(0.5, 0) * sc.gamma(0.5), abs=abs_thresh, rel=rel_thresh)

    def test_07(self):
        value = rl.gammaincc(1.0, 0, False)
        assert(value) == pytest.approx(sc.gammaincc(1.0, 0) * sc.gamma(1.0), abs=abs_thresh, rel=rel_thresh)

    def test_08(self):
        value = rl.gammaincc(2.0, 1e-6, False)
        assert(value) == pytest.approx(sc.gammaincc(2.0, 1e-6) * sc.gamma(2.0), abs=abs_thresh, rel=rel_thresh)

    def test_09(self):
        value = rl.gammaincc(5.0, 1e-6, False)
        assert(value) == pytest.approx(sc.gammaincc(5.0, 1e-6) * sc.gamma(5.0), abs=abs_thresh, rel=rel_thresh)

    def test_10(self):
        value = rl.gammaincc(100, 100, False)
        assert(value) == pytest.approx(sc.gammaincc(100, 100) * sc.gamma(100), abs=abs_thresh, rel=rel_thresh)

    def test_11(self):
        value = rl.gammaincc(1000, 1000, False)
        assert(value) == pytest.approx(sc.gammaincc(1000, 1000) * sc.gamma(1000), abs=abs_thresh, rel=rel_thresh)

    def test_12(self):
        value = rl.gammaincc(2.0, 1e6, False)
        assert(value) == pytest.approx(sc.gammaincc(2.0, 1e6) * sc.gamma(2.0), abs=abs_thresh, rel=rel_thresh)

    def test_13(self):
        value = rl.gammaincc(5.0, 1e6, False)
        assert(value) == pytest.approx(sc.gammaincc(5.0, 1e6) * sc.gamma(5.0), abs=abs_thresh, rel=rel_thresh)

    def test_14(self):
        value = rl.gammaincc(1.0, 1.0, False)
        assert(value) == pytest.approx(sc.gammaincc(1.0, 1.0) * sc.gamma(1.0), abs=abs_thresh, rel=rel_thresh)

    def test_15(self):
        value = rl.gammaincc(1.0, 10.0, False)
        assert(value) == pytest.approx(sc.gammaincc(1.0, 10.0) * sc.gamma(1.0), abs=abs_thresh, rel=rel_thresh)

#-----------------------------------------------------------------------------#
# ---- BETA(a, b)
#-----------------------------------------------------------------------------#
class Testbeta:
    def test_01(self):
        value = rl.beta(2.0, 3.0)
        assert value == pytest.approx(sc.beta(2.0, 3.0), abs=abs_thresh, rel=rel_thresh)

    def test_02(self):
        value = rl.beta(0.5, 0.5)
        assert value == pytest.approx(sc.beta(0.5, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_03(self):
        value = rl.beta(1.0, 1.0)
        assert value == pytest.approx(sc.beta(1.0, 1.0), abs=abs_thresh, rel=rel_thresh)

    def test_04(self):
        value = rl.beta(0.0001, 0.0001)
        assert value == pytest.approx(sc.beta(0.0001, 0.0001), abs=abs_thresh, rel=rel_thresh)

    def test_05(self):
        value = rl.beta(1000.0, 1000.0)
        assert value == pytest.approx(sc.beta(1000.0, 1000.0), abs=abs_thresh, rel=rel_thresh)

    def test_06(self):
        value = rl.beta(0.1, 1000.0)
        assert value == pytest.approx(sc.beta(0.1, 1000.0), abs=abs_thresh, rel=rel_thresh)

    def test_07(self):
        value = rl.beta(1000.0, 0.1)
        assert value == pytest.approx(sc.beta(1000.0, 0.1), abs=abs_thresh, rel=rel_thresh)

    def test_08(self):
        value = rl.beta(0.000001, 0.000001)
        assert value == pytest.approx(sc.beta(0.000001, 0.000001), abs=abs_thresh, rel=rel_thresh)

    def test_09(self):
        value = rl.beta(1e6, 1e6)
        assert value == pytest.approx(sc.beta(1e6, 1e6), abs=abs_thresh, rel=rel_thresh)

#-----------------------------------------------------------------------------#
# ---- LBETA(a, b)
#-----------------------------------------------------------------------------#
class Testbetaln:
    def test_01(self):
        value = rl.lbeta(2.0, 3.0)
        assert value == pytest.approx(sc.betaln(2.0, 3.0), abs=abs_thresh, rel=rel_thresh)

    def test_02(self):
        value = rl.lbeta(0.5, 0.5)
        assert value == pytest.approx(sc.betaln(0.5, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_03(self):
        value = rl.lbeta(1.0, 1.0)
        assert value == pytest.approx(sc.betaln(1.0, 1.0), abs=abs_thresh, rel=rel_thresh)

    def test_04(self):
        value = rl.lbeta(0.0001, 0.0001)
        assert value == pytest.approx(sc.betaln(0.0001, 0.0001), abs=abs_thresh, rel=rel_thresh)

    def test_05(self):
        value = rl.lbeta(1000.0, 1000.0)
        assert value == pytest.approx(sc.betaln(1000.0, 1000.0), abs=abs_thresh, rel=rel_thresh)

    def test_06(self):
        value = rl.lbeta(0.1, 1000.0)
        assert value == pytest.approx(sc.betaln(0.1, 1000.0), abs=abs_thresh, rel=rel_thresh)

    def test_07(self):
        value = rl.lbeta(1000.0, 0.1)
        assert value == pytest.approx(sc.betaln(1000.0, 0.1), abs=abs_thresh, rel=rel_thresh)

    def test_08(self):
        value = rl.lbeta(0.000001, 0.000001)
        assert value == pytest.approx(sc.betaln(0.000001, 0.000001), abs=abs_thresh, rel=rel_thresh)

    def test_09(self):
        value = rl.lbeta(1e6, 1e6)
        assert value == pytest.approx(sc.betaln(1e6, 1e6), abs=abs_thresh, rel=rel_thresh)


#-----------------------------------------------------------------------------#
# ---- BETAINC(a, b, x, regularized)
#-----------------------------------------------------------------------------#
class Testbetainc_reg:
    def test_01(self):
        value = rl.betainc(1.0, 1.0, 0.0)
        assert value == pytest.approx(sc.betainc(1.0, 1.0, 0.0), abs=abs_thresh, rel=rel_thresh)

    def test_02(self):
        value = rl.betainc(1.0, 1.0, 1.0)
        assert value == pytest.approx(sc.betainc(1.0, 1.0, 1.0), abs=abs_thresh, rel=rel_thresh)

    def test_03(self):
        value = rl.betainc(0.5, 0.5, 0.5)
        assert value == pytest.approx(sc.betainc(0.5, 0.5, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_04(self):
        value = rl.betainc(1e-6, 1e-6, 0.5)
        assert value == pytest.approx(sc.betainc(1e-6, 1e-6, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_05(self):
        value = rl.betainc(1e6, 1e6+1, 0.5)
        assert value == pytest.approx(sc.betainc(1e6, 1e6+1, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_06(self):
        value = rl.betainc(2.0, 3.0, 0.5)
        assert value == pytest.approx(sc.betainc(2.0, 3.0, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_07(self):
        value = rl.betainc(5.0, 2.0, 0.3)
        assert value == pytest.approx(sc.betainc(5.0, 2.0, 0.3), abs=abs_thresh, rel=rel_thresh)

    def test_08(self):
        value = rl.betainc(3.0, 3.0, 0.7)
        assert value == pytest.approx(sc.betainc(3.0, 3.0, 0.7), abs=abs_thresh, rel=rel_thresh)

    def test_09(self):
        value = rl.betainc(0.1, 0.1, 0.9)
        assert value == pytest.approx(sc.betainc(0.1, 0.1, 0.9), abs=abs_thresh, rel=rel_thresh)

    def test_10(self):
        value = rl.betainc(10.0, 20.0, 0.99)
        assert value == pytest.approx(sc.betainc(10.0, 20.0, 0.99), abs=abs_thresh, rel=rel_thresh)

    def test_11(self):
        value = rl.betainc(20.0, 10.0, 0.01)
        assert value == pytest.approx(sc.betainc(20.0, 10.0, 0.01), abs=abs_thresh, rel=rel_thresh)

    def test_12(self):
        value = rl.betainc(0.01, 0.01, 0.5)
        assert value == pytest.approx(sc.betainc(0.01, 0.01, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_13(self):
        value = rl.betainc(100.0, 100.0, 0.5)
        assert value == pytest.approx(sc.betainc(100.0, 100.0, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_14(self):
        value = rl.betainc(0.5, 100.0, 0.99)
        assert value == pytest.approx(sc.betainc(0.5, 100.0, 0.99), abs=abs_thresh, rel=rel_thresh)

    def test_15(self):
        value = rl.betainc(100.0, 0.5, 0.01)
        assert value == pytest.approx(sc.betainc(100.0, 0.5, 0.01), abs=abs_thresh, rel=rel_thresh)

    def test_16(self):
        value = rl.betainc(25, 25, 0.51)
        assert value == pytest.approx(sc.betainc(25, 25, 0.51), abs=abs_thresh, rel=rel_thresh)

    def test_17(self):
        value = rl.betainc(25, 25, 0.49)
        assert value == pytest.approx(sc.betainc(25, 25, 0.49), abs=abs_thresh, rel=rel_thresh)

    def test_18(self):
        value = rl.betainc(10, 5, 0.7)
        assert value == pytest.approx(sc.betainc(10, 5, 0.7), abs=abs_thresh, rel=rel_thresh)

    def test_19(self):
        value = rl.betainc(10, 5, 0.3)
        assert value == pytest.approx(sc.betainc(10, 5, 0.3), abs=abs_thresh, rel=rel_thresh)

    def test_20(self):
        value = rl.betainc(25, 25, 0.7)
        assert value == pytest.approx(sc.betainc(25, 25, 0.7), abs=abs_thresh, rel=rel_thresh)

    def test_21(self):
        value = rl.betainc(25, 25, 0.3)
        assert value == pytest.approx(sc.betainc(25, 25, 0.3), abs=abs_thresh, rel=rel_thresh)

    def test_22(self):
        value = rl.betainc(1e5, 1e5+1, 0.5)
        assert value == pytest.approx(sc.betainc(1e5, 1e5+1, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_23(self):
        value = rl.betainc(1e4, 1e4+1, 0.5)
        assert value == pytest.approx(sc.betainc(1e4, 1e4+1, 0.5), abs=abs_thresh, rel=rel_thresh)
    
    def test_24(self):
        value = rl.betainc(1025, 1000, 0.345)
        assert value == pytest.approx(sc.betainc(1025, 1000, 0.345), abs=abs_thresh, rel=rel_thresh)

    def test_25(self):
        value = rl.betainc(1000, 1000, 0.49)
        assert value == pytest.approx(sc.betainc(1000, 1000, 0.49), abs=abs_thresh, rel=rel_thresh)

    def test_26(self):
        value = rl.betainc(0.5, 5.0, 0.2)
        assert value == pytest.approx(sc.betainc(0.5, 5.0, 0.2), abs=abs_thresh, rel=rel_thresh)

    def test_27(self):
        value = rl.betainc(1, 20, 0.1)
        assert value == pytest.approx(sc.betainc(1, 20, 0.1), abs=abs_thresh, rel=rel_thresh)

    def test_28(self):
        value = rl.betainc(2.5, 3.0, 0.4)
        assert value == pytest.approx(sc.betainc(2.5, 3.0, 0.4), abs=abs_thresh, rel=rel_thresh)

    def test_29(self):
        value = rl.betainc(123, 456, 0.789)
        assert value == pytest.approx(sc.betainc(123, 456, 0.789), abs=abs_thresh, rel=rel_thresh)

    def test_30(self):
        value = rl.betainc(101, 404, 0.1337)
        assert value == pytest.approx(sc.betainc(101, 404, 0.1337), abs=abs_thresh, rel=rel_thresh)

    def test_31(self):
        value = rl.betainc(1e8, 1e8+1, 0.5)
        assert value == pytest.approx(sc.betainc(1e8, 1e8+1, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_32(self):
        value = rl.betainc(1e10, 1e10+1, 0.5)
        assert value == pytest.approx(sc.betainc(1e10, 1e10+1, 0.5), abs=abs_thresh, rel=rel_thresh)
        
    def test_33(self):
        value = rl.betainc(3e10, 3e10+1, 0.5)
        assert value == pytest.approx(sc.betainc(3e10, 3e10+1, 0.5), abs=abs_thresh, rel=rel_thresh)

class Testbetainc_nonreg:
    def test_01(self):
        value = rl.betainc(1.0, 1.0, 0.0, False)
        assert value == pytest.approx(sc.betainc(1.0, 1.0, 0.0) * sc.beta(1.0, 1.0), abs=abs_thresh, rel=rel_thresh)

    def test_02(self):
        value = rl.betainc(1.0, 1.0, 1.0, False)
        assert value == pytest.approx(sc.betainc(1.0, 1.0, 1.0) * sc.beta(1.0, 1.0), abs=abs_thresh, rel=rel_thresh)

    def test_03(self):
        value = rl.betainc(0.5, 0.5, 0.5, False)
        assert value == pytest.approx(sc.betainc(0.5, 0.5, 0.5) * sc.beta(0.5, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_04(self):
        value = rl.betainc(1e-6, 1e-6, 0.5, False)
        assert value == pytest.approx(sc.betainc(1e-6, 1e-6, 0.5) * sc.beta(1e-6, 1e-6), abs=abs_thresh, rel=rel_thresh)

    def test_05(self):
        value = rl.betainc(1e6, 1e6+1, 0.5, False)
        assert value == pytest.approx(sc.betainc(1e6, 1e6+1, 0.5) * sc.beta(1e6, 1e6+1), abs=abs_thresh, rel=rel_thresh)

    def test_06(self):
        value = rl.betainc(2.0, 3.0, 0.5, False)
        assert value == pytest.approx(sc.betainc(2.0, 3.0, 0.5) * sc.beta(2.0, 3.0), abs=abs_thresh, rel=rel_thresh)

    def test_07(self):
        value = rl.betainc(5.0, 2.0, 0.3, False)
        assert value == pytest.approx(sc.betainc(5.0, 2.0, 0.3) * sc.beta(5.0, 2.0), abs=abs_thresh, rel=rel_thresh)

    def test_08(self):
        value = rl.betainc(3.0, 3.0, 0.7, False)
        assert value == pytest.approx(sc.betainc(3.0, 3.0, 0.7) * sc.beta(3.0, 3.0), abs=abs_thresh, rel=rel_thresh)

    def test_09(self):
        value = rl.betainc(0.1, 0.1, 0.9, False)
        assert value == pytest.approx(sc.betainc(0.1, 0.1, 0.9) * sc.beta(0.1, 0.1), abs=abs_thresh, rel=rel_thresh)

    def test_10(self):
        value = rl.betainc(10.0, 20.0, 0.99, False)
        assert value == pytest.approx(sc.betainc(10.0, 20.0, 0.99) * sc.beta(10.0, 20.0), abs=abs_thresh, rel=rel_thresh)

    def test_11(self):
        value = rl.betainc(20.0, 10.0, 0.01, False)
        assert value == pytest.approx(sc.betainc(20.0, 10.0, 0.01) * sc.beta(20.0, 10.0), abs=abs_thresh, rel=rel_thresh)

    def test_12(self):
        value = rl.betainc(0.01, 0.01, 0.5, False)
        assert value == pytest.approx(sc.betainc(0.01, 0.01, 0.5) * sc.beta(0.01, 0.01), abs=abs_thresh, rel=rel_thresh)

    def test_13(self):
        value = rl.betainc(100.0, 100.0, 0.5, False)
        assert value == pytest.approx(sc.betainc(100.0, 100.0, 0.5) * sc.beta(100.0, 100.0), abs=abs_thresh, rel=rel_thresh)

    def test_14(self):
        value = rl.betainc(0.5, 100.0, 0.99, False)
        assert value == pytest.approx(sc.betainc(0.5, 100.0, 0.99) * sc.beta(0.5, 100.0), abs=abs_thresh, rel=rel_thresh)

    def test_15(self):
        value = rl.betainc(100.0, 0.5, 0.01, False)
        assert value == pytest.approx(sc.betainc(100.0, 0.5, 0.01) * sc.beta(100.0, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_16(self):
        value = rl.betainc(25, 25, 0.51, False)
        assert value == pytest.approx(sc.betainc(25, 25, 0.51) * sc.beta(25, 25), abs=abs_thresh, rel=rel_thresh)

    def test_17(self):
        value = rl.betainc(25, 25, 0.49, False)
        assert value == pytest.approx(sc.betainc(25, 25, 0.49) * sc.beta(25, 25), abs=abs_thresh, rel=rel_thresh)

    def test_18(self):
        value = rl.betainc(10, 5, 0.7, False)
        assert value == pytest.approx(sc.betainc(10, 5, 0.7) * sc.beta(10, 5), abs=abs_thresh, rel=rel_thresh)

    def test_19(self):
        value = rl.betainc(10, 5, 0.3, False)
        assert value == pytest.approx(sc.betainc(10, 5, 0.3) * sc.beta(10, 5), abs=abs_thresh, rel=rel_thresh)

    def test_20(self):
        value = rl.betainc(25, 25, 0.7, False)
        assert value == pytest.approx(sc.betainc(25, 25, 0.7) * sc.beta(25, 25), abs=abs_thresh, rel=rel_thresh)

    def test_21(self):
        value = rl.betainc(25, 25, 0.3, False)
        assert value == pytest.approx(sc.betainc(25, 25, 0.3) * sc.beta(25, 25), abs=abs_thresh, rel=rel_thresh)

    def test_22(self):
        value = rl.betainc(1e5, 1e5+1, 0.5, False)
        assert value == pytest.approx(sc.betainc(1e5, 1e5+1, 0.5) * sc.beta(1e5, 1e5+1), abs=abs_thresh, rel=rel_thresh)

    def test_23(self):
        value = rl.betainc(1e4, 1e4+1, 0.5, False)
        assert value == pytest.approx(sc.betainc(1e4, 1e4+1, 0.5) * sc.beta(1e4, 1e4+1), abs=abs_thresh, rel=rel_thresh)

    def test_24(self):
        value = rl.betainc(1025, 1000, 0.345, False)
        assert value == pytest.approx(sc.betainc(1025, 1000, 0.345) * sc.beta(1025, 1000), abs=abs_thresh, rel=rel_thresh)

    def test_25(self):
        value = rl.betainc(1000, 1000, 0.49, False)
        assert value == pytest.approx(sc.betainc(1000, 1000, 0.49) * sc.beta(1000, 1000), abs=abs_thresh, rel=rel_thresh)

    def test_26(self):
        value = rl.betainc(0.5, 5.0, 0.2, False)
        assert value == pytest.approx(sc.betainc(0.5, 5.0, 0.2) * sc.beta(0.5, 5.0), abs=abs_thresh, rel=rel_thresh)

    def test_27(self):
        value = rl.betainc(1, 20, 0.1, False)
        assert value == pytest.approx(sc.betainc(1, 20, 0.1) * sc.beta(1, 20), abs=abs_thresh, rel=rel_thresh)

    def test_28(self):
        value = rl.betainc(2.5, 3.0, 0.4, False)
        assert value == pytest.approx(sc.betainc(2.5, 3.0, 0.4) * sc.beta(2.5, 3.0), abs=abs_thresh, rel=rel_thresh)

    def test_29(self):
        value = rl.betainc(123, 456, 0.789, False)
        assert value == pytest.approx(sc.betainc(123, 456, 0.789) * sc.beta(123, 456), abs=abs_thresh, rel=rel_thresh)

    def test_30(self):
        value = rl.betainc(101, 404, 0.1337, False)
        assert value == pytest.approx(sc.betainc(101, 404, 0.1337) * sc.beta(101, 404), abs=abs_thresh, rel=rel_thresh)

    def test_31(self):
        value = rl.betainc(1e8, 1e8+1, 0.5, False)
        assert value == pytest.approx(sc.betainc(1e8, 1e8+1, 0.5) * sc.beta(1e8, 1e8+1), abs=abs_thresh, rel=rel_thresh)

    def test_32(self):
        value = rl.betainc(1e10, 1e10+1, 0.5, False)
        assert value == pytest.approx(sc.betainc(1e10, 1e10+1, 0.5) * sc.beta(1e10, 1e10+1), abs=abs_thresh, rel=rel_thresh)

    def test_33(self):
        value = rl.betainc(3e10, 3e10+1, 0.5, False)
        assert value == pytest.approx(sc.betainc(3e10, 3e10+1, 0.5) * sc.beta(1e10, 1e10+1), abs=abs_thresh, rel=rel_thresh)

#-----------------------------------------------------------------------------#
# ---- BETAINCC(a, b, x, regularized)
#-----------------------------------------------------------------------------#
class Testbetaincc_reg:
    def test_01(self):
        value = rl.betaincc(1.0, 1.0, 0.0)
        assert value == pytest.approx(sc.betaincc(1.0, 1.0, 0.0), abs=abs_thresh, rel=rel_thresh)

    def test_02(self):
        value = rl.betaincc(1.0, 1.0, 1.0)
        assert value == pytest.approx(sc.betaincc(1.0, 1.0, 1.0), abs=abs_thresh, rel=rel_thresh)

    def test_03(self):
        value = rl.betaincc(0.5, 0.5, 0.5)
        assert value == pytest.approx(sc.betaincc(0.5, 0.5, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_04(self):
        value = rl.betaincc(1e-6, 1e-6, 0.5)
        assert value == pytest.approx(sc.betaincc(1e-6, 1e-6, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_05(self):
        value = rl.betaincc(1e6, 1e6+1, 0.5)
        assert value == pytest.approx(sc.betaincc(1e6, 1e6+1, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_06(self):
        value = rl.betaincc(2.0, 3.0, 0.5)
        assert value == pytest.approx(sc.betaincc(2.0, 3.0, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_07(self):
        value = rl.betaincc(5.0, 2.0, 0.3)
        assert value == pytest.approx(sc.betaincc(5.0, 2.0, 0.3), abs=abs_thresh, rel=rel_thresh)

    def test_08(self):
        value = rl.betaincc(3.0, 3.0, 0.7)
        assert value == pytest.approx(sc.betaincc(3.0, 3.0, 0.7), abs=abs_thresh, rel=rel_thresh)

    def test_09(self):
        value = rl.betaincc(0.1, 0.1, 0.9)
        assert value == pytest.approx(sc.betaincc(0.1, 0.1, 0.9), abs=abs_thresh, rel=rel_thresh)

    def test_10(self):
        value = rl.betaincc(10.0, 20.0, 0.99)
        assert value == pytest.approx(sc.betaincc(10.0, 20.0, 0.99), abs=abs_thresh, rel=rel_thresh)

    def test_11(self):
        value = rl.betaincc(20.0, 10.0, 0.01)
        assert value == pytest.approx(sc.betaincc(20.0, 10.0, 0.01), abs=abs_thresh, rel=rel_thresh)

    def test_12(self):
        value = rl.betaincc(0.01, 0.01, 0.5)
        assert value == pytest.approx(sc.betaincc(0.01, 0.01, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_13(self):
        value = rl.betaincc(100.0, 100.0, 0.5)
        assert value == pytest.approx(sc.betaincc(100.0, 100.0, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_14(self):
        value = rl.betaincc(0.5, 100.0, 0.99)
        assert value == pytest.approx(sc.betaincc(0.5, 100.0, 0.99), abs=abs_thresh, rel=rel_thresh)

    def test_15(self):
        value = rl.betaincc(100.0, 0.5, 0.01)
        assert value == pytest.approx(sc.betaincc(100.0, 0.5, 0.01), abs=abs_thresh, rel=rel_thresh)

    def test_16(self):
        value = rl.betaincc(25, 25, 0.51)
        assert value == pytest.approx(sc.betaincc(25, 25, 0.51), abs=abs_thresh, rel=rel_thresh)

    def test_17(self):
        value = rl.betaincc(25, 25, 0.49)
        assert value == pytest.approx(sc.betaincc(25, 25, 0.49), abs=abs_thresh, rel=rel_thresh)

    def test_18(self):
        value = rl.betaincc(10, 5, 0.7)
        assert value == pytest.approx(sc.betaincc(10, 5, 0.7), abs=abs_thresh, rel=rel_thresh)

    def test_19(self):
        value = rl.betaincc(10, 5, 0.3)
        assert value == pytest.approx(sc.betaincc(10, 5, 0.3), abs=abs_thresh, rel=rel_thresh)

    def test_20(self):
        value = rl.betaincc(25, 25, 0.7)
        assert value == pytest.approx(sc.betaincc(25, 25, 0.7), abs=abs_thresh, rel=rel_thresh)

    def test_21(self):
        value = rl.betaincc(25, 25, 0.3)
        assert value == pytest.approx(sc.betaincc(25, 25, 0.3), abs=abs_thresh, rel=rel_thresh)

    def test_22(self):
        value = rl.betaincc(1e5, 1e5+1, 0.5)
        assert value == pytest.approx(sc.betaincc(1e5, 1e5+1, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_23(self):
        value = rl.betaincc(1e4, 1e4+1, 0.5)
        assert value == pytest.approx(sc.betaincc(1e4, 1e4+1, 0.5), abs=abs_thresh, rel=rel_thresh)
    
    def test_24(self):
        value = rl.betaincc(1025, 1000, 0.345)
        assert value == pytest.approx(sc.betaincc(1025, 1000, 0.345), abs=abs_thresh, rel=rel_thresh)

    def test_25(self):
        value = rl.betaincc(1000, 1000, 0.49)
        assert value == pytest.approx(sc.betaincc(1000, 1000, 0.49), abs=abs_thresh, rel=rel_thresh)

    def test_26(self):
        value = rl.betaincc(0.5, 5.0, 0.2)
        assert value == pytest.approx(sc.betaincc(0.5, 5.0, 0.2), abs=abs_thresh, rel=rel_thresh)

    def test_27(self):
        value = rl.betaincc(1, 20, 0.1)
        assert value == pytest.approx(sc.betaincc(1, 20, 0.1), abs=abs_thresh, rel=rel_thresh)

    def test_28(self):
        value = rl.betaincc(2.5, 3.0, 0.4)
        assert value == pytest.approx(sc.betaincc(2.5, 3.0, 0.4), abs=abs_thresh, rel=rel_thresh)

    def test_29(self):
        value = rl.betaincc(123, 456, 0.789)
        assert value == pytest.approx(sc.betaincc(123, 456, 0.789), abs=abs_thresh, rel=rel_thresh)

    def test_30(self):
        value = rl.betaincc(101, 404, 0.1337)
        assert value == pytest.approx(sc.betaincc(101, 404, 0.1337), abs=abs_thresh, rel=rel_thresh)

    def test_31(self):
        value = rl.betaincc(1e8, 1e8+1, 0.5)
        assert value == pytest.approx(sc.betaincc(1e8, 1e8+1, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_32(self):
        value = rl.betaincc(1e10, 1e10+1, 0.5)
        assert value == pytest.approx(sc.betaincc(1e10, 1e10+1, 0.5), abs=abs_thresh, rel=rel_thresh)
        
    def test_33(self):
        value = rl.betaincc(3e10, 3e10+1, 0.5)
        assert value == pytest.approx(sc.betaincc(3e10, 3e10+1, 0.5), abs=abs_thresh, rel=rel_thresh)

class Testbetaincc_nonreg:
    def test_01(self):
        value = rl.betaincc(1.0, 1.0, 0.0, False)
        assert value == pytest.approx(sc.betaincc(1.0, 1.0, 0.0) * sc.beta(1.0, 1.0), abs=abs_thresh, rel=rel_thresh)

    def test_02(self):
        value = rl.betaincc(1.0, 1.0, 1.0, False)
        assert value == pytest.approx(sc.betaincc(1.0, 1.0, 1.0) * sc.beta(1.0, 1.0), abs=abs_thresh, rel=rel_thresh)

    def test_03(self):
        value = rl.betaincc(0.5, 0.5, 0.5, False)
        assert value == pytest.approx(sc.betaincc(0.5, 0.5, 0.5) * sc.beta(0.5, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_04(self):
        value = rl.betaincc(1e-6, 1e-6, 0.5, False)
        assert value == pytest.approx(sc.betaincc(1e-6, 1e-6, 0.5) * sc.beta(1e-6, 1e-6), abs=abs_thresh, rel=rel_thresh)

    def test_05(self):
        value = rl.betaincc(1e6, 1e6+1, 0.5, False)
        assert value == pytest.approx(sc.betaincc(1e6, 1e6+1, 0.5) * sc.beta(1e6, 1e6+1), abs=abs_thresh, rel=rel_thresh)

    def test_06(self):
        value = rl.betaincc(2.0, 3.0, 0.5, False)
        assert value == pytest.approx(sc.betaincc(2.0, 3.0, 0.5) * sc.beta(2.0, 3.0), abs=abs_thresh, rel=rel_thresh)

    def test_07(self):
        value = rl.betaincc(5.0, 2.0, 0.3, False)
        assert value == pytest.approx(sc.betaincc(5.0, 2.0, 0.3) * sc.beta(5.0, 2.0), abs=abs_thresh, rel=rel_thresh)

    def test_08(self):
        value = rl.betaincc(3.0, 3.0, 0.7, False)
        assert value == pytest.approx(sc.betaincc(3.0, 3.0, 0.7) * sc.beta(3.0, 3.0), abs=abs_thresh, rel=rel_thresh)

    def test_09(self):
        value = rl.betaincc(0.1, 0.1, 0.9, False)
        assert value == pytest.approx(sc.betaincc(0.1, 0.1, 0.9) * sc.beta(0.1, 0.1), abs=abs_thresh, rel=rel_thresh)

    def test_10(self):
        value = rl.betaincc(10.0, 20.0, 0.99, False)
        assert value == pytest.approx(sc.betaincc(10.0, 20.0, 0.99) * sc.beta(10.0, 20.0), abs=abs_thresh, rel=rel_thresh)

    def test_11(self):
        value = rl.betaincc(20.0, 10.0, 0.01, False)
        assert value == pytest.approx(sc.betaincc(20.0, 10.0, 0.01) * sc.beta(20.0, 10.0), abs=abs_thresh, rel=rel_thresh)

    def test_12(self):
        value = rl.betaincc(0.01, 0.01, 0.5, False)
        assert value == pytest.approx(sc.betaincc(0.01, 0.01, 0.5) * sc.beta(0.01, 0.01), abs=abs_thresh, rel=rel_thresh)

    def test_13(self):
        value = rl.betaincc(100.0, 100.0, 0.5, False)
        assert value == pytest.approx(sc.betaincc(100.0, 100.0, 0.5) * sc.beta(100.0, 100.0), abs=abs_thresh, rel=rel_thresh)

    def test_14(self):
        value = rl.betaincc(0.5, 100.0, 0.99, False)
        assert value == pytest.approx(sc.betaincc(0.5, 100.0, 0.99) * sc.beta(0.5, 100.0), abs=abs_thresh, rel=rel_thresh)

    def test_15(self):
        value = rl.betaincc(100.0, 0.5, 0.01, False)
        assert value == pytest.approx(sc.betaincc(100.0, 0.5, 0.01) * sc.beta(100.0, 0.5), abs=abs_thresh, rel=rel_thresh)

    def test_16(self):
        value = rl.betaincc(25, 25, 0.51, False)
        assert value == pytest.approx(sc.betaincc(25, 25, 0.51) * sc.beta(25, 25), abs=abs_thresh, rel=rel_thresh)

    def test_17(self):
        value = rl.betaincc(25, 25, 0.49, False)
        assert value == pytest.approx(sc.betaincc(25, 25, 0.49) * sc.beta(25, 25), abs=abs_thresh, rel=rel_thresh)

    def test_18(self):
        value = rl.betaincc(10, 5, 0.7, False)
        assert value == pytest.approx(sc.betaincc(10, 5, 0.7) * sc.beta(10, 5), abs=abs_thresh, rel=rel_thresh)

    def test_19(self):
        value = rl.betaincc(10, 5, 0.3, False)
        assert value == pytest.approx(sc.betaincc(10, 5, 0.3) * sc.beta(10, 5), abs=abs_thresh, rel=rel_thresh)

    def test_20(self):
        value = rl.betaincc(25, 25, 0.7, False)
        assert value == pytest.approx(sc.betaincc(25, 25, 0.7) * sc.beta(25, 25), abs=abs_thresh, rel=rel_thresh)

    def test_21(self):
        value = rl.betaincc(25, 25, 0.3, False)
        assert value == pytest.approx(sc.betaincc(25, 25, 0.3) * sc.beta(25, 25), abs=abs_thresh, rel=rel_thresh)

    def test_22(self):
        value = rl.betaincc(1e5, 1e5+1, 0.5, False)
        assert value == pytest.approx(sc.betaincc(1e5, 1e5+1, 0.5) * sc.beta(1e5, 1e5+1), abs=abs_thresh, rel=rel_thresh)

    def test_23(self):
        value = rl.betaincc(1e4, 1e4+1, 0.5, False)
        assert value == pytest.approx(sc.betaincc(1e4, 1e4+1, 0.5) * sc.beta(1e4, 1e4+1), abs=abs_thresh, rel=rel_thresh)

    def test_24(self):
        value = rl.betaincc(1025, 1000, 0.345, False)
        assert value == pytest.approx(sc.betaincc(1025, 1000, 0.345) * sc.beta(1025, 1000), abs=abs_thresh, rel=rel_thresh)

    def test_25(self):
        value = rl.betaincc(1000, 1000, 0.49, False)
        assert value == pytest.approx(sc.betaincc(1000, 1000, 0.49) * sc.beta(1000, 1000), abs=abs_thresh, rel=rel_thresh)

    def test_26(self):
        value = rl.betaincc(0.5, 5.0, 0.2, False)
        assert value == pytest.approx(sc.betaincc(0.5, 5.0, 0.2) * sc.beta(0.5, 5.0), abs=abs_thresh, rel=rel_thresh)

    def test_27(self):
        value = rl.betaincc(1, 20, 0.1, False)
        assert value == pytest.approx(sc.betaincc(1, 20, 0.1) * sc.beta(1, 20), abs=abs_thresh, rel=rel_thresh)

    def test_28(self):
        value = rl.betaincc(2.5, 3.0, 0.4, False)
        assert value == pytest.approx(sc.betaincc(2.5, 3.0, 0.4) * sc.beta(2.5, 3.0), abs=abs_thresh, rel=rel_thresh)

    def test_29(self):
        value = rl.betaincc(123, 456, 0.789, False)
        assert value == pytest.approx(sc.betaincc(123, 456, 0.789) * sc.beta(123, 456), abs=abs_thresh, rel=rel_thresh)

    def test_30(self):
        value = rl.betaincc(101, 404, 0.1337, False)
        assert value == pytest.approx(sc.betaincc(101, 404, 0.1337) * sc.beta(101, 404), abs=abs_thresh, rel=rel_thresh)

    def test_31(self):
        value = rl.betaincc(1e8, 1e8+1, 0.5, False)
        assert value == pytest.approx(sc.betaincc(1e8, 1e8+1, 0.5) * sc.beta(1e8, 1e8+1), abs=abs_thresh, rel=rel_thresh)

    def test_32(self):
        value = rl.betaincc(1e10, 1e10+1, 0.5, False)
        assert value == pytest.approx(sc.betaincc(1e10, 1e10+1, 0.5) * sc.beta(1e10, 1e10+1), abs=abs_thresh, rel=rel_thresh)

    def test_33(self):
        value = rl.betaincc(3e10, 3e10+1, 0.5, False)
        assert value == pytest.approx(sc.betaincc(3e10, 3e10+1, 0.5) * sc.beta(1e10, 1e10+1), abs=abs_thresh, rel=rel_thresh)

#-----------------------------------------------------------------------------#
# ---- FACTORIAL(n)
#-----------------------------------------------------------------------------#
class Testfactorial:
    def test_01(self):
        value = rl.factorial(0)
        assert(value) == pytest.approx(sc.factorial(0), abs=abs_thresh, rel=rel_thresh)

    def test_02(self):
        value = rl.factorial(1)
        assert(value) == pytest.approx(sc.factorial(1), abs=abs_thresh, rel=rel_thresh)

    def test_03(self):
        value = rl.factorial(5)
        assert(value) == pytest.approx(sc.factorial(5), abs=abs_thresh, rel=rel_thresh)

    def test_04(self):
        value = rl.factorial(10)
        assert(value) == pytest.approx(sc.factorial(10), abs=abs_thresh, rel=rel_thresh)

    def test_05(self):
        value = rl.factorial(20)
        assert(value) == pytest.approx(sc.factorial(20), abs=abs_thresh, rel=rel_thresh)

    def test_06(self):
        value = rl.factorial(50)
        assert(value) == pytest.approx(sc.factorial(50), abs=abs_thresh, rel=rel_thresh)

    def test_07(self):
        value = rl.factorial(100)
        assert(value) == pytest.approx(sc.factorial(100), abs=abs_thresh, rel=rel_thresh)

    def test_08(self):
        value = rl.factorial(170)
        assert(value) == pytest.approx(sc.factorial(170), abs=abs_thresh, rel=rel_thresh)

#-----------------------------------------------------------------------------#
# ---- ERROR FUNCTION(n)
#-----------------------------------------------------------------------------#
class Testerf:
    def test_01(self):
        value = rl.erf(0.0)
        assert value == pytest.approx(sc.erf(0.0), abs=abs_thresh, rel=rel_thresh)

    def test_02(self):
        value = rl.erf(-0.0)
        assert value == pytest.approx(sc.erf(-0.0), abs=abs_thresh, rel=rel_thresh)

    def test_03(self):
        value = rl.erf(1e-10)
        assert value == pytest.approx(sc.erf(1e-10), abs=abs_thresh, rel=rel_thresh)

    def test_04(self):
        value = rl.erf(-1e-10)
        assert value == pytest.approx(sc.erf(-1e-10), abs=abs_thresh, rel=rel_thresh)

    def test_05(self):
        value = rl.erf(0.1)
        assert value == pytest.approx(sc.erf(0.1), abs=abs_thresh, rel=rel_thresh)

    def test_06(self):
        value = rl.erf(-0.1)
        assert value == pytest.approx(sc.erf(-0.1), abs=abs_thresh, rel=rel_thresh)

    def test_07(self):
        value = rl.erf(0.5)
        assert value == pytest.approx(sc.erf(0.5), abs=abs_thresh, rel=rel_thresh)

    def test_08(self):
        value = rl.erf(-0.5)
        assert value == pytest.approx(sc.erf(-0.5), abs=abs_thresh, rel=rel_thresh)

    def test_09(self):
        value = rl.erf(1.0)
        assert value == pytest.approx(sc.erf(1.0), abs=abs_thresh, rel=rel_thresh)

    def test_10(self):
        value = rl.erf(-1.0)
        assert value == pytest.approx(sc.erf(-1.0), abs=abs_thresh, rel=rel_thresh)

    def test_11(self):
        value = rl.erf(2.0)
        assert value == pytest.approx(sc.erf(2.0), abs=abs_thresh, rel=rel_thresh)

    def test_12(self):
        value = rl.erf(-2.0)
        assert value == pytest.approx(sc.erf(-2.0), abs=abs_thresh, rel=rel_thresh)

    def test_13(self):
        value = rl.erf(5.0)
        assert value == pytest.approx(sc.erf(5.0), abs=abs_thresh, rel=rel_thresh)

    def test_14(self):
        value = rl.erf(-5.0)
        assert value == pytest.approx(sc.erf(-5.0), abs=abs_thresh, rel=rel_thresh)

    def test_15(self):
        value = rl.erf(10.0)
        assert value == pytest.approx(sc.erf(10.0), abs=abs_thresh, rel=rel_thresh)

    def test_16(self):
        value = rl.erf(-10.0)
        assert value == pytest.approx(sc.erf(-10.0), abs=abs_thresh, rel=rel_thresh)

    def test_17(self):
        value = rl.erf(1e-300)
        assert value == pytest.approx(sc.erf(1e-300), abs=abs_thresh, rel=rel_thresh)

    def test_18(self):
        value = rl.erf(-1e-300)
        assert value == pytest.approx(sc.erf(-1e-300), abs=abs_thresh, rel=rel_thresh)

    def test_19(self):
        value = rl.erf(0.35)
        assert value == pytest.approx(sc.erf(0.35), abs=abs_thresh, rel=rel_thresh)

    def test_20(self):
        value = rl.erf(0.46875)
        assert value == pytest.approx(sc.erf(0.46875), abs=abs_thresh, rel=rel_thresh)

    def test_21(self):
        value = rl.erf(0.469)
        assert value == pytest.approx(sc.erf(0.469), abs=abs_thresh, rel=rel_thresh)

    def test_22(self):
        value = rl.erf(0.467)
        assert value == pytest.approx(sc.erf(0.467), abs=abs_thresh, rel=rel_thresh)

    def test_23(self):
        value = rl.erf(3.9)
        assert value == pytest.approx(sc.erf(3.9), abs=abs_thresh, rel=rel_thresh)

    def test_24(self):
        value = rl.erf(4.0)
        assert value == pytest.approx(sc.erf(4.0), abs=abs_thresh, rel=rel_thresh)

    def test_25(self):
        value = rl.erf(4.1)
        assert value == pytest.approx(sc.erf(4.1), abs=abs_thresh, rel=rel_thresh)

    def test_26(self):
        value = rl.erf(6)
        assert value == pytest.approx(sc.erf(6), abs=abs_thresh, rel=rel_thresh)

    def test_27(self):
        value = rl.erf(7)
        assert value == pytest.approx(sc.erf(7), abs=abs_thresh, rel=rel_thresh)

    def test_28(self):
        value = rl.erf(8)
        assert value == pytest.approx(sc.erf(8), abs=abs_thresh, rel=rel_thresh)

    def test_29(self):
        value = rl.erf(9)
        assert value == pytest.approx(sc.erf(9), abs=abs_thresh, rel=rel_thresh)

    def test_30(self):
        value = rl.erf(1e-11)
        assert value == pytest.approx(sc.erf(1e-11), abs=abs_thresh, rel=rel_thresh)

class Testerfc:
    def test_01(self):
        value = rl.erfc(0.0)
        assert value == pytest.approx(sc.erfc(0.0), abs=abs_thresh, rel=rel_thresh)

    def test_02(self):
        value = rl.erfc(-0.0)
        assert value == pytest.approx(sc.erfc(-0.0), abs=abs_thresh, rel=rel_thresh)

    def test_03(self):
        value = rl.erfc(1e-10)
        assert value == pytest.approx(sc.erfc(1e-10), abs=abs_thresh, rel=rel_thresh)

    def test_04(self):
        value = rl.erfc(-1e-10)
        assert value == pytest.approx(sc.erfc(-1e-10), abs=abs_thresh, rel=rel_thresh)

    def test_05(self):
        value = rl.erfc(0.1)
        assert value == pytest.approx(sc.erfc(0.1), abs=abs_thresh, rel=rel_thresh)

    def test_06(self):
        value = rl.erfc(-0.1)
        assert value == pytest.approx(sc.erfc(-0.1), abs=abs_thresh, rel=rel_thresh)

    def test_07(self):
        value = rl.erfc(0.5)
        assert value == pytest.approx(sc.erfc(0.5), abs=abs_thresh, rel=rel_thresh)

    def test_08(self):
        value = rl.erfc(-0.5)
        assert value == pytest.approx(sc.erfc(-0.5), abs=abs_thresh, rel=rel_thresh)

    def test_09(self):
        value = rl.erfc(1.0)
        assert value == pytest.approx(sc.erfc(1.0), abs=abs_thresh, rel=rel_thresh)

    def test_10(self):
        value = rl.erfc(-1.0)
        assert value == pytest.approx(sc.erfc(-1.0), abs=abs_thresh, rel=rel_thresh)

    def test_11(self):
        value = rl.erfc(2.0)
        assert value == pytest.approx(sc.erfc(2.0), abs=abs_thresh, rel=rel_thresh)

    def test_12(self):
        value = rl.erfc(-2.0)
        assert value == pytest.approx(sc.erfc(-2.0), abs=abs_thresh, rel=rel_thresh)

    def test_13(self):
        value = rl.erfc(5.0)
        assert value == pytest.approx(sc.erfc(5.0), abs=abs_thresh, rel=rel_thresh)

    def test_14(self):
        value = rl.erfc(-5.0)
        assert value == pytest.approx(sc.erfc(-5.0), abs=abs_thresh, rel=rel_thresh)

    def test_15(self):
        value = rl.erfc(10.0)
        assert value == pytest.approx(sc.erfc(10.0), abs=abs_thresh, rel=rel_thresh)

    def test_16(self):
        value = rl.erfc(-10.0)
        assert value == pytest.approx(sc.erfc(-10.0), abs=abs_thresh, rel=rel_thresh)

    def test_17(self):
        value = rl.erfc(1e-300)
        assert value == pytest.approx(sc.erfc(1e-300), abs=abs_thresh, rel=rel_thresh)

    def test_18(self):
        value = rl.erfc(-1e-300)
        assert value == pytest.approx(sc.erfc(-1e-300), abs=abs_thresh, rel=rel_thresh)

    def test_19(self):
        value = rl.erfc(0.35)
        assert value == pytest.approx(sc.erfc(0.35), abs=abs_thresh, rel=rel_thresh)

    def test_20(self):
        value = rl.erfc(0.46875)
        assert value == pytest.approx(sc.erfc(0.46875), abs=abs_thresh, rel=rel_thresh)

    def test_21(self):
        value = rl.erfc(0.469)
        assert value == pytest.approx(sc.erfc(0.469), abs=abs_thresh, rel=rel_thresh)

    def test_22(self):
        value = rl.erfc(0.467)
        assert value == pytest.approx(sc.erfc(0.467), abs=abs_thresh, rel=rel_thresh)

    def test_23(self):
        value = rl.erfc(3.9)
        assert value == pytest.approx(sc.erfc(3.9), abs=abs_thresh, rel=rel_thresh)

    def test_24(self):
        value = rl.erfc(4.0)
        assert value == pytest.approx(sc.erfc(4.0), abs=abs_thresh, rel=rel_thresh)

    def test_25(self):
        value = rl.erfc(4.1)
        assert value == pytest.approx(sc.erfc(4.1), abs=abs_thresh, rel=rel_thresh)

    def test_26(self):
        value = rl.erfc(6)
        assert value == pytest.approx(sc.erfc(6), abs=abs_thresh, rel=rel_thresh)

    def test_27(self):
        value = rl.erfc(7)
        assert value == pytest.approx(sc.erfc(7), abs=abs_thresh, rel=rel_thresh)

    def test_28(self):
        value = rl.erfc(8)
        assert value == pytest.approx(sc.erfc(8), abs=abs_thresh, rel=rel_thresh)

    def test_29(self):
        value = rl.erfc(9)
        assert value == pytest.approx(sc.erfc(9), abs=abs_thresh, rel=rel_thresh)

    def test_30(self):
        value = rl.erfc(1e-11)
        assert value == pytest.approx(sc.erfc(1e-11), abs=abs_thresh, rel=rel_thresh)