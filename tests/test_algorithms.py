"""Independent, small numerical fixtures target sign, connectivity and geometry."""
import unittest
import cv2
import numpy as np
from q1_conv_freq.core import convolve2d,convolve_separable,gaussian_vector,centered_dft,centered_idft,sobel_gradients
from q2_edge.core import hysteresis,classify,nms_quantized,zero_crossings
from q3_stitching.geometry import dlt,ransac_homography,project_points,global_transforms,inverse_warp_bilinear

class AlgorithmTests(unittest.TestCase):
    def test_nonsymmetric_convolution_orientation(self):
        a=np.zeros((9,9));a[4,4]=1
        k=np.array([[1,2,4],[8,16,32],[64,128,256]],float)
        np.testing.assert_array_equal(convolve2d(a,k)[3:6,3:6],k)

    def test_separable_all_borders(self):
        a=np.random.default_rng(3).normal(size=(17,21))
        v=np.array([1.,2.,3.]);h=np.array([-1.,4.,2.,5.,1.])
        for border in ('zero','replicate','reflect'):
            np.testing.assert_allclose(convolve2d(a,np.outer(v,h),border),convolve_separable(a,v,h,border),atol=1e-12)

    def test_sobel_positive_ramp(self):
        a=np.tile(np.arange(20,dtype=float),(20,1))
        gx,gy=sobel_gradients(a)
        np.testing.assert_allclose(gx[1:-1,1:-1],8.)
        np.testing.assert_allclose(gy,0.)

    def test_gaussian_constant_preservation(self):
        g=gaussian_vector(15,2.)
        np.testing.assert_allclose(convolve_separable(np.full((20,22),73.),g,g),73.,atol=1e-12)

    def test_fft_odd_and_even_roundtrip(self):
        for shape in ((15,17),(16,18)):
            a=np.random.default_rng(2).normal(size=shape)
            np.testing.assert_allclose(centered_idft(centered_dft(a)).real,a,atol=1e-12)

    def test_hysteresis_long_diagonal_and_island(self):
        state=np.zeros((10,12),np.uint8)
        state[1,1]=2
        for i in range(2,8):state[i,i]=1
        state[1,9]=1
        edge=hysteresis(state)
        self.assertEqual(int(edge.sum()),7)
        self.assertFalse(edge[1,9])

    def test_zero_crossing_requires_contrast(self):
        a=np.full((8,8),-2.);a[:,4:]=2
        out=zero_crossings(a,3)
        self.assertTrue(out[2:6,3:5].any())
        self.assertFalse(zero_crossings(a,5).any())

    def test_normalized_dlt_large_coordinates(self):
        rng=np.random.default_rng(2)
        source=rng.uniform(10000,20000,size=(40,2))
        h=np.array([[1.02,.02,200.],[-.03,.98,-100.],[1e-6,-2e-6,1.]])
        target=project_points(h,source)
        np.testing.assert_allclose(project_points(dlt(source,target),source),target,atol=1e-6)

    def test_ransac_with_outliers(self):
        rng=np.random.default_rng(12)
        source=rng.uniform(0,1000,size=(100,2))
        h=np.array([[1.02,.02,70.],[-.03,.98,-20.],[1e-5,-2e-5,1.]])
        expected=project_points(h,source)
        target=expected+rng.normal(0,.15,expected.shape)
        target[:30]=rng.uniform(0,1000,size=(30,2))
        estimate,inside,stats=ransac_homography(source,target,threshold=1.,seed=4)
        self.assertGreaterEqual(inside.sum(),68)
        self.assertLess(np.mean(np.linalg.norm(project_points(estimate,source[30:])-expected[30:],axis=1)),.2)

    def test_chain_direction_and_inverse(self):
        h1=np.array([[1.,0,100],[0,1,0],[0,0,1]])
        h2=np.array([[1.,0,70],[0,1,10],[0,0,1]])
        result=global_transforms([h1,h2],1)
        np.testing.assert_allclose(result[0],h1)
        np.testing.assert_allclose(result[2],np.linalg.inv(h2))

    def test_inverse_warp_black_is_valid(self):
        a=np.zeros((10,14,3),np.uint8);a[3:6,4:7]=200
        warped,mask=inverse_warp_bilinear(a,np.eye(3),(14,10))
        np.testing.assert_array_equal(warped,a)
        self.assertTrue(mask.all())

    def test_inverse_warp_fractional_translation(self):
        a=np.tile(np.arange(20,dtype=np.uint8)*10,(15,1))
        t=np.array([[1.,0,.5],[0,1,.25],[0,0,1]])
        warped,mask=inverse_warp_bilinear(a,t,(23,18))
        self.assertEqual(int(warped[4,8]),75)
        self.assertFalse(mask[0,0])

if __name__=='__main__':unittest.main()
