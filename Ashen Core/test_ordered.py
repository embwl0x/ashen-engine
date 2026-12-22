import tempfile
from pathlib import Path
import unittest
import numpy as np
from PIL import Image
import moderngl as gl
from ashen_core import Renderer
from ashen_core.examples import colonnade
from ashen_core.ordered_v1 import render, Sample

class Check:
    version = 1
    def __init__(self,fail=''):
        self.prepare = (self.allocate,)
        self.stages = (self.base,self.highlight)
        self.calls = []
        self.fail = fail
    def bind(self,h):
        self.host = h
    def samples(self,k):
        return (Sample(.0),Sample(.1))
    def allocate(self):
        self.temp = self.host.keep(self.host.context.simple_framebuffer((2,2)))
        self.temp.use()
        self.calls.append('setup')
        if self.fail=='setup':
            raise RuntimeError('setup')
    def base(self,s):
        self.calls.append('base')
        self.host.display.use()
        self.host.display.clear(float(s.seconds>0)/255,0,0,1)
    def highlight(self,s):
        self.calls.append('highlight')
        if self.fail=='draw':
            c=self.host.context
            c.depth_func='<='
            c.enable(gl.PROGRAM_POINT_SIZE | gl.BLEND)
            self.host.display.depth_mask=False
            self.host.display.color_mask=(False,False,False,False)
            c.scissor=(0,0,2,2)
            self.temp.use()
            raise RuntimeError('draw')
        self.host.display.clear(0,1,0,1,viewport=(0,0,9,1))

class Tests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file=Path(tmp.name)/'frame.png'
        self.r=Renderer(96,54,shadow_size=64,samples=1)
        self.addCleanup(self.r.close)
    def test_order_mean_flip_and_once(self):
        p=Check()
        render(self.r,p,[(0,self.file),(2,self.file.with_name('b.png'))])
        self.assertEqual(p.calls,['setup']+['base','highlight']*4)
        a=np.asarray(Image.open(self.file))
        self.assertEqual(a.shape,(54,96,3))
        self.assertEqual(a[0,0].tolist(),[1,0,0])
        self.assertEqual(a[-1,0].tolist(),[0,255,0])
    def test_return_to_stock_after_setup_and_draw_errors(self):
        scene=colonnade()
        before=self.r.render(*scene)
        self.assertGreater(np.ptp(before),50)
        for failure in ('setup','draw'):
            p=Check(failure)
            with self.assertRaisesRegex(RuntimeError,failure):
                render(self.r,p,[(0,self.file)])
            self.assertFalse(self.file.exists())
            self.assertEqual(type(p.temp.mglo).__name__,'InvalidObject')
            np.testing.assert_array_equal(before,self.r.render(*scene))
            self.assertEqual(self.r.ctx.error,'GL_NO_ERROR')
        render(self.r,Check(),[(0,self.file)])
        self.assertTrue(self.file.exists())
    def test_invalid_requests(self):
        with self.assertRaises(ValueError): Sample(float('nan'))
        with self.assertRaises(ValueError): Sample(0,0,float('inf'))
        with self.assertRaises(ValueError): Sample(-1)
        for attr,value in [('version',2),('samples',lambda k:()),('stages',()),('stages',(Check.base,Check.base))]:
            p=Check()
            setattr(p,attr,value)
            with self.assertRaises(ValueError): render(self.r,p,[(0,self.file)])
            self.assertEqual(p.calls,[])
        with self.assertRaises(FileExistsError):render(self.r,Check(),[(0,self.file),(1,self.file)])
        self.file.write_bytes(b'untouched')
        with self.assertRaises(FileExistsError):render(self.r,Check(),[(0,self.file)])
        self.assertEqual(self.file.read_bytes(),b'untouched')

if __name__=='__main__':unittest.main(verbosity=2)
