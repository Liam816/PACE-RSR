import unittest
import numpy as np
from capture23.registration import sensor
from build import TABLE
from . import feedback as fb, vision


class FeedbackTests(unittest.TestCase):
    def test_image_measurement_and_missing_observations(self):
        tracker = fb.TopTracker.__new__(fb.TopTracker)
        tracker.eye, tracker.axes = sensor('head')
        tracker.half = np.array([.23,.17,.13])
        tracker.T = np.eye(4)
        tracker.T[:3,:3], tracker.T[:3,3] = tracker.axes, tracker.eye
        local = np.array([[-.2,.14],[.2,.14],[.2,-.14],[-.2,-.14]])
        xyz = np.c_[local@[[0,1],[-1,0]]+[1.3,.482],np.full(4,TABLE+.26)]
        uv = vision.project(tracker.T,xyz)
        np.testing.assert_allclose(tracker.fit(uv,local), [1.3,.482,90],atol=1e-5)
        self.assertIsNone(tracker.fit(uv[:2],local[:2]))
        uv[0] += 8.
        self.assertIsNone(tracker.fit(uv,local))

    def test_response_and_stop(self):
        self.assertEqual(fb.decision(True,True,.05,1.,.12,6.,True)[0],'probe')
        self.assertLess(fb.decision(True,False,.14,1.,.12,6.,True)[1],
                        fb.decision(True,False,.04,1.,.12,6.,True)[1])
        self.assertLess(fb.lengthen(.01,1.)[1],0)
        self.assertTrue(fb.satisfied(.001,.1,0,0))
        self.assertFalse(fb.satisfied(.001,.1,.01,0))
        self.assertFalse(fb.satisfied(.001,.9,0,0))

    def test_phase_clock_and_hand_switch(self):
        trace = [dict(tick=100,mode='probe',hand='R'),dict(tick=148,mode='reverse',hand='L')]
        result = fb.columns(trace,np.array([99,100,147,148,155]),155)
        np.testing.assert_array_equal(result['observation.feedback_hand'],[0,2,2,1,0])
        with self.assertRaises(ValueError):
            fb.columns(trace[::-1],np.arange(10),155)

    def test_measured_contact_required_for_each_stroke(self):
        touch = np.zeros((20, 2), bool)
        touch[8:12, 1] = True
        ev = dict(termination='settled', push_i=3, square_i=5,
                  strokes=[dict(stage='square_i',start=5,end=19,hand=1,first=9)],
                  feedback=[dict(tick=9,stage='square_i',mode='probe',hand='R',contact=True)])
        self.assertTrue(fb.validate(ev, touch))
        touch[8, 0] = True
        self.assertFalse(fb.validate(ev, touch))
        touch[8, 0] = False
        ev['feedback'][0]['hand'] = 'L'
        self.assertFalse(fb.validate(ev, touch))
        ev['feedback'] = []
        self.assertFalse(fb.validate(ev, touch))
