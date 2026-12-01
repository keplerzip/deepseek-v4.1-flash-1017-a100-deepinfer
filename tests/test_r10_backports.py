"""Fixtures for the adapted image-span and mixed-address sampler paths."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from vllm.models.deepseek_v41.common.mm_preprocess import IMAGE, IMAGE_START, IMAGE_END, IMAGE_NEW_LINE
from vllm.models.deepseek_v41.common.vl_cudagraph import DeepseekV4VLEncoderCudaGraphMixin
from vllm.v1.sample.ops import topk_topp_triton as sampling


class BackportTests(unittest.TestCase):
    def test_eager_vision_spans_match_reference_exactly(self):
        for dtype in (torch.float16, torch.bfloat16):
            delims = SimpleNamespace(image_start=torch.tensor([11.,12.]), image_end=torch.tensor([31.,32.]),
                                     image_newline=torch.tensor([21.,22.]))
            for seq in ([IMAGE_START,IMAGE,IMAGE_NEW_LINE,IMAGE_END],
                        [IMAGE_START,IMAGE,IMAGE,IMAGE_NEW_LINE,IMAGE,IMAGE,IMAGE_NEW_LINE,IMAGE_END]):
                types = torch.tensor(seq)
                values = torch.arange(2*seq.count(IMAGE),dtype=dtype).reshape(-1,2)
                reference = torch.empty((len(seq),2),dtype=dtype)
                reference[types == IMAGE_START] = delims.image_start.to(dtype)
                reference[types == IMAGE_END] = delims.image_end.to(dtype)
                reference[types == IMAGE_NEW_LINE] = delims.image_newline.to(dtype)
                reference[types == IMAGE] = values
                actual = DeepseekV4VLEncoderCudaGraphMixin._build_image_span(delims, values, types)
                self.assertTrue(torch.equal(actual, reference))

    def test_mixed_alignment_cannot_reuse_cached_launch(self):
        vocab = 129280
        k = torch.tensor([8], dtype=torch.int32)
        p = torch.tensor([.8], dtype=torch.float32)
        aligned = torch.empty(1,vocab)
        misaligned = torch.empty(vocab+1)[1:].reshape(1,vocab)
        self.assertEqual(aligned.data_ptr() % 16, 0)
        self.assertNotEqual(misaligned.data_ptr() % 16, 0)
        for logits, expect_aligned in ((aligned, True),(misaligned,False)):
            key = sampling.Key(logits.device,1,vocab,vocab,True,True,expect_aligned)
            seen = []
            def jit(*args):
                seen.append(args[-1])
                return logits
            with patch.dict(sampling._PLANS, {} if expect_aligned else {key:object()}, clear=True), \
                 patch.object(sampling,'launch_jit',jit):
                sampling.apply_top_k_top_p_triton(logits,k,p)
            self.assertEqual(seen,[key])
