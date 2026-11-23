
import unittest
import numpy as np
import torch
from torch import nn
import wide_parent_residual_expert as p


class WideParentResidualTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        torch.set_num_threads(2)

    def test_zero_correction_preserves_parent_and_band(self):
        model=p.ParentResidualExpert()
        values=torch.randn(2,13,64,72)
        parent=torch.randn(2,64,72)
        band=torch.randint(0,2,parent.shape)
        output=model(values)
        final=p.corrected_output(output,parent,band)
        torch.testing.assert_close(final[:,0],parent,rtol=0,atol=0)
        with torch.no_grad():
            model.correction[-1].bias.fill_(2)
        final=p.corrected_output(model(values),parent,band)
        torch.testing.assert_close(final[:,0],parent+2*band)
        torch.testing.assert_close(final[:,0][band==0],parent[band==0])

    def test_final_mask_loss_trains_correction_and_boundary(self):
        model=p.ParentResidualExpert()
        values=torch.randn(2,13,64,64)
        parent=torch.full((2,64,64),-1.0)
        target=torch.zeros(2,64,64,dtype=torch.uint8)
        target[:,27:38,27:38]=1
        target[:,:3]=255
        output=p.corrected_output(model(values),parent,torch.ones_like(parent))
        loss=p.base.expert_loss(output,target)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(model.correction[-1].weight.grad.abs().sum().item(),0)
        self.assertGreater(model.boundary.weight.grad.abs().sum().item(),0)
        model.zero_grad(set_to_none=True)
        with torch.no_grad(): model.correction[-1].weight.fill_(0.05)
        p.corrected_output(model(values),parent,torch.ones_like(parent))[:,:1].square().mean().backward()
        self.assertGreater(model.boundary.weight.grad.abs().sum().item(),0)

    def test_augment_keeps_parent_and_rgb_aligned(self):
        rgb=torch.arange(2*3*5*7).reshape(2,3,5,7)
        parent=rgb[:,0].float()
        band=(rgb[:,0]%2).byte()
        for k in range(4):
            for flip in (False,True):
                a,b,c=p.augment((rgb,parent,band),k,flip)
                torch.testing.assert_close(a[:,0].float(),b)
                torch.testing.assert_close((a[:,0]%2).byte(),c)

    def test_parent_input_tiling_and_flip_alignment(self):
        class EchoParent(nn.Module):
            def forward(self,values):
                return torch.cat((values[:,-1:],torch.zeros_like(values[:,-1:])),1)
        rgb=np.zeros((43,57,3),dtype=np.uint8)
        parent=np.linspace(-3,3,43*57,dtype=np.float32).reshape(43,57)
        points=np.array([0,56,57,1000,43*57-1])
        lut=torch.from_numpy(p.base.YCBCR_VALID_LUT.reshape(-1))
        actual=p.correction_points([EchoParent()],rgb,parent,points,lut,torch.device("cpu"),tile=32)
        expected=1/(1+np.exp(-parent.ravel()[points]))
        np.testing.assert_allclose(actual,expected,rtol=1e-6,atol=1e-7)


class WiderBandTests(unittest.TestCase):
    def test_expansion_matches_full_image_band_on_supervised_core(self):
        rng=np.random.default_rng(9)
        for height,width in [(177,193),(39,47)]:
            y,x=np.mgrid[:height,:width]
            masks=[np.zeros((height,width),bool),np.ones((height,width),bool),
                   x>=width//2,(x-width//2)**2+(y-height//2)**2<17**2]
            sparse=np.zeros((height,width),bool)
            sparse[rng.integers(height,size=5),rng.integers(width,size=5)]=True
            masks.append(sparse)
            for mask in masks:
                b16=(p.base.ndimage.maximum_filter(mask,33,mode="nearest") !=
                     p.base.ndimage.minimum_filter(mask,33,mode="nearest"))
                b32=(p.base.ndimage.maximum_filter(mask,65,mode="nearest") !=
                     p.base.ndimage.minimum_filter(mask,65,mode="nearest"))
                for top,left in [(-50,-50),(-7,11),(25,33),(height-50,width-50)]:
                    rows,cols=p.base.crop_axes(mask.shape,top,left,128,128)
                    patch=b16[np.ix_(rows,cols)][None].astype(np.uint8)
                    actual=p.expand_band(patch,16)[0]
                    expected=b32[np.ix_(rows,cols)]
                    real_y=top+np.arange(128); real_x=left+np.arange(128)
                    valid=((real_y>=0)&(real_y<height))[:,None]&((real_x>=0)&(real_x<width))[None,:]
                    valid[:24]=False; valid[-24:]=False
                    valid[:,:24]=False; valid[:,-24:]=False
                    np.testing.assert_array_equal(actual[valid],expected[valid])

    def test_32_pixel_inference_band_and_legacy_radius_preserved(self):
        mask=np.zeros((80,160),bool); mask[:,80:]=True
        self.assertEqual(len(p.editable(mask)),80*64)
        self.assertEqual(len(p.base.editable(mask)),80*32)
        self.assertEqual(p.base.RADIUS,16)

    def test_requested_widths_and_correction_head(self):
        model=p.ParentResidualExpert()
        self.assertEqual(model.stem[0].out_channels,48)
        self.assertEqual(tuple(stage[1].out_channels for stage in model.down),(64,96,128))
        self.assertEqual(model.correction[0].out_channels,48)
        self.assertEqual(model.correction[0].in_channels,49)
        self.assertEqual(sum(t.numel() for t in model.parameters()),727442)

