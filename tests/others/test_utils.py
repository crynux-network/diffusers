# coding=utf-8
# Copyright 2026 HuggingFace Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib
import os
import warnings

import pytest
import torch

from diffusers import FasterCacheConfig, PyramidAttentionBroadcastConfig, __version__
from diffusers.utils import deprecate, torch_utils
from diffusers.utils.torch_utils import TorchDeviceBackend, empty_device_cache, get_device

from ..testing_utils import CaptureLogger, Expectations, require_gguf_version_greater_or_equal, str_to_bool


# Used to test the hub
USER = "__DUMMY_TRANSFORMERS_USER__"
ENDPOINT_STAGING = "https://hub-ci.huggingface.co"

# Not critical, only usable on the sandboxed CI instance.
TOKEN = "hf_94wBhPGp6KrrTH3KDchhKpRxZwd6dmHWLL"


class TestDeprecate:
    higher_version = ".".join([str(int(__version__.split(".")[0]) + 1)] + __version__.split(".")[1:])
    lower_version = "0.0.1"

    @pytest.mark.parametrize("config_class", [FasterCacheConfig, PyramidAttentionBroadcastConfig])
    def test_cache_current_timestep_callback_deprecation(self, config_class):
        with pytest.warns(
            FutureWarning,
            match=r"`current_timestep_callback` is deprecated and will be removed in version 0\.45\.0\.",
        ):
            config_class(current_timestep_callback=lambda: 500)

    def test_deprecate_function_arg(self):
        kwargs = {"deprecated_arg": 4}

        with pytest.warns(FutureWarning) as warning:
            output = deprecate("deprecated_arg", self.higher_version, "message", take_from=kwargs)

        assert output == 4
        assert (
            str(warning[0].message)
            == f"The `deprecated_arg` argument is deprecated and will be removed in version {self.higher_version}."
            " message"
        )

    def test_deprecate_function_arg_tuple(self):
        kwargs = {"deprecated_arg": 4}

        with pytest.warns(FutureWarning) as warning:
            output = deprecate(("deprecated_arg", self.higher_version, "message"), take_from=kwargs)

        assert output == 4
        assert (
            str(warning[0].message)
            == f"The `deprecated_arg` argument is deprecated and will be removed in version {self.higher_version}."
            " message"
        )

    def test_deprecate_function_args(self):
        kwargs = {"deprecated_arg_1": 4, "deprecated_arg_2": 8}
        with pytest.warns(FutureWarning) as warning:
            output_1, output_2 = deprecate(
                ("deprecated_arg_1", self.higher_version, "Hey"),
                ("deprecated_arg_2", self.higher_version, "Hey"),
                take_from=kwargs,
            )
        assert output_1 == 4
        assert output_2 == 8
        assert (
            str(warning[0].message) == "The `deprecated_arg_1` argument is deprecated and will be removed in version"
            f" {self.higher_version}. Hey"
        )
        assert (
            str(warning[1].message) == "The `deprecated_arg_2` argument is deprecated and will be removed in version"
            f" {self.higher_version}. Hey"
        )

    def test_deprecate_function_incorrect_arg(self):
        kwargs = {"deprecated_arg": 4}

        with pytest.raises(TypeError) as error:
            deprecate(("wrong_arg", self.higher_version, "message"), take_from=kwargs)

        assert "test_deprecate_function_incorrect_arg in" in str(error.value)
        assert "line" in str(error.value)
        assert "got an unexpected keyword argument `deprecated_arg`" in str(error.value)

    def test_deprecate_arg_no_kwarg(self):
        with pytest.warns(FutureWarning) as warning:
            deprecate(("deprecated_arg", self.higher_version, "message"))

        assert (
            str(warning[0].message)
            == f"`deprecated_arg` is deprecated and will be removed in version {self.higher_version}. message"
        )

    def test_deprecate_args_no_kwarg(self):
        with pytest.warns(FutureWarning) as warning:
            deprecate(
                ("deprecated_arg_1", self.higher_version, "Hey"),
                ("deprecated_arg_2", self.higher_version, "Hey"),
            )
        assert (
            str(warning[0].message)
            == f"`deprecated_arg_1` is deprecated and will be removed in version {self.higher_version}. Hey"
        )
        assert (
            str(warning[1].message)
            == f"`deprecated_arg_2` is deprecated and will be removed in version {self.higher_version}. Hey"
        )

    def test_deprecate_class_obj(self):
        class Args:
            arg = 5

        with pytest.warns(FutureWarning) as warning:
            arg = deprecate(("arg", self.higher_version, "message"), take_from=Args())

        assert arg == 5
        assert (
            str(warning[0].message)
            == f"The `arg` attribute is deprecated and will be removed in version {self.higher_version}. message"
        )

    def test_deprecate_class_objs(self):
        class Args:
            arg = 5
            foo = 7

        with pytest.warns(FutureWarning) as warning:
            arg_1, arg_2 = deprecate(
                ("arg", self.higher_version, "message"),
                ("foo", self.higher_version, "message"),
                ("does not exist", self.higher_version, "message"),
                take_from=Args(),
            )

        assert arg_1 == 5
        assert arg_2 == 7
        assert (
            str(warning[0].message)
            == f"The `arg` attribute is deprecated and will be removed in version {self.higher_version}. message"
        )
        assert (
            str(warning[1].message)
            == f"The `foo` attribute is deprecated and will be removed in version {self.higher_version}. message"
        )

    def test_deprecate_incorrect_version(self):
        kwargs = {"deprecated_arg": 4}

        with pytest.raises(ValueError) as error:
            deprecate(("wrong_arg", self.lower_version, "message"), take_from=kwargs)

        assert (
            str(error.value)
            == "The deprecation tuple ('wrong_arg', '0.0.1', 'message') should be removed since diffusers' version"
            f" {__version__} is >= {self.lower_version}"
        )

    def test_deprecate_incorrect_no_standard_warn(self):
        with pytest.warns(FutureWarning) as warning:
            deprecate(("deprecated_arg", self.higher_version, "This message is better!!!"), standard_warn=False)

        assert str(warning[0].message) == "This message is better!!!"

    def test_deprecate_stacklevel(self):
        with pytest.warns(FutureWarning) as warning:
            deprecate(("deprecated_arg", self.higher_version, "This message is better!!!"), standard_warn=False)
        assert str(warning[0].message) == "This message is better!!!"
        assert "diffusers/tests/others/test_utils.py" in warning[0].filename

    def test_deprecate_testing_utils_module(self):
        import diffusers.utils.testing_utils

        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            importlib.reload(diffusers.utils.testing_utils)

        deprecation_warnings = [w for w in caught_warnings if issubclass(w.category, FutureWarning)]
        assert len(deprecation_warnings) >= 1, "Expected at least one FutureWarning from diffusers.utils.testing_utils"

        messages = [str(w.message) for w in deprecation_warnings]
        assert any("diffusers.utils.testing_utils" in msg for msg in messages), (
            f"Expected a deprecation warning mentioning 'diffusers.utils.testing_utils', got: {messages}"
        )
        assert any(
            "diffusers.utils.testing_utils is deprecated and will be removed in a future version." in msg
            for msg in messages
        ), f"Expected deprecation message substring not found, got: {messages}"


class TestFourierFilter:
    """Tests for :func:`diffusers.utils.torch_utils.fourier_filter` (FreeU helper)."""

    def _run_without_complexhalf_warning(self, dtype):
        import torch

        from diffusers.utils.torch_utils import fourier_filter

        x = torch.randn(1, 4, 32, 32, dtype=dtype)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            out = fourier_filter(x, threshold=1, scale=0.5)

        messages = [str(w.message) for w in caught]
        assert not any("ComplexHalf" in m for m in messages), (
            f"Unexpected ComplexHalf warning emitted by fourier_filter: {messages}"
        )
        return out

    def test_fourier_filter_float16_no_complexhalf_warning(self):
        import torch

        out = self._run_without_complexhalf_warning(torch.float16)
        assert out.dtype == torch.float16

    def test_fourier_filter_bfloat16_no_complexhalf_warning(self):
        import torch

        out = self._run_without_complexhalf_warning(torch.bfloat16)
        assert out.dtype == torch.bfloat16

    def test_fourier_filter_preserves_dtype_and_shape(self):
        import torch

        from diffusers.utils.torch_utils import fourier_filter

        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            x = torch.randn(2, 3, 16, 16, dtype=dtype)
            out = fourier_filter(x, threshold=1, scale=0.5)
            assert out.dtype == dtype
            assert out.shape == x.shape


class TestTorchStateDict:
    """Tests for :class:`diffusers.utils.state_dict_utils._TorchStateDict`."""

    @pytest.mark.parametrize("disable_mmap", [False, True])
    def test_load_state_dict_carries_safetensors_metadata(self, tmp_path, disable_mmap):
        import safetensors.torch
        import torch

        from diffusers.models.model_loading_utils import load_state_dict

        checkpoint_file = os.path.join(tmp_path, "model.safetensors")
        safetensors.torch.save_file(
            {"weight": torch.ones(2, 2)}, checkpoint_file, metadata={"format": "pt", "alpha": "8"}
        )

        state_dict = load_state_dict(checkpoint_file, disable_mmap=disable_mmap)

        assert isinstance(state_dict, dict), f"Expected a dict subclass, got {type(state_dict)}"
        assert list(state_dict.keys()) == ["weight"], f"Unexpected keys: {list(state_dict.keys())}"
        assert state_dict.metadata == {"format": "pt", "alpha": "8"}, f"Unexpected metadata: {state_dict.metadata}"

    def test_load_state_dict_without_metadata(self, tmp_path):
        import safetensors.torch
        import torch

        from diffusers.models.model_loading_utils import load_state_dict

        checkpoint_file = os.path.join(tmp_path, "model.safetensors")
        safetensors.torch.save_file({"weight": torch.ones(2, 2)}, checkpoint_file)

        state_dict = load_state_dict(checkpoint_file)

        assert state_dict.metadata == {}, f"Unexpected metadata: {state_dict.metadata}"

    def test_load_state_dict_from_pickle(self, tmp_path):
        import torch

        from diffusers.models.model_loading_utils import load_state_dict
        from diffusers.utils.state_dict_utils import _TorchStateDict

        checkpoint_file = os.path.join(tmp_path, "model.bin")
        torch.save({"weight": torch.ones(2, 2)}, checkpoint_file)

        state_dict = load_state_dict(checkpoint_file)

        assert isinstance(state_dict, _TorchStateDict), f"Expected _TorchStateDict, got {type(state_dict)}"
        assert list(state_dict.keys()) == ["weight"], f"Unexpected keys: {list(state_dict.keys())}"
        assert state_dict.metadata == {}, f"Unexpected metadata: {state_dict.metadata}"

    @require_gguf_version_greater_or_equal("0.10.0")
    def test_load_state_dict_carries_gguf_fields(self, tmp_path):
        import gguf
        import numpy as np

        from diffusers.models.model_loading_utils import load_state_dict

        checkpoint_file = os.path.join(tmp_path, "model.gguf")
        writer = gguf.GGUFWriter(checkpoint_file, "flux")
        writer.add_uint32("test.layers", 3)
        writer.add_array("test.names", ["a", "b"])
        writer.add_tensor("weight", np.ones((2, 2), dtype=np.float32))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()

        state_dict = load_state_dict(checkpoint_file)

        assert list(state_dict.keys()) == ["weight"], f"Unexpected keys: {list(state_dict.keys())}"
        assert state_dict.metadata["general.architecture"] == "flux", f"Unexpected metadata: {state_dict.metadata}"
        assert state_dict.metadata["test.layers"] == 3, f"Unexpected metadata: {state_dict.metadata}"
        assert state_dict.metadata["test.names"] == ["a", "b"], f"Unexpected metadata: {state_dict.metadata}"

    @require_gguf_version_greater_or_equal("0.10.0")
    def test_load_gguf_checkpoint_metadata_only(self, tmp_path):
        import gguf
        import numpy as np

        from diffusers.models.model_loading_utils import load_gguf_checkpoint

        checkpoint_file = os.path.join(tmp_path, "model.gguf")
        writer = gguf.GGUFWriter(checkpoint_file, "flux")
        writer.add_tensor("weight", np.ones((2, 2), dtype=np.float32))
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()

        state_dict = load_gguf_checkpoint(checkpoint_file, return_tensors=False)

        assert list(state_dict.keys()) == [], f"Expected no tensors, got {list(state_dict.keys())}"
        assert state_dict.metadata["general.architecture"] == "flux", f"Unexpected metadata: {state_dict.metadata}"


class TestRandnTensor:
    """Tests for :func:`diffusers.utils.torch_utils.randn_tensor`."""

    def test_mps_suppresses_cpu_generator_info_log(self):
        import torch

        from diffusers.utils import logging as diffusers_logging
        from diffusers.utils import torch_utils

        from ..testing_utils import CaptureLogger

        gen = torch.Generator(device="cpu")
        diffusers_logging.set_verbosity_info()

        def _capture(target_device):
            with CaptureLogger(torch_utils.logger) as cl:
                try:
                    torch_utils.randn_tensor((1, 2), generator=gen, device=target_device, dtype=torch.float32)
                except (AssertionError, RuntimeError):
                    pass
            return cl.out

        mps_out = _capture("mps")
        assert "moved to" not in mps_out, f"MPS target should not emit the CPU-fallback info log, got: {mps_out}"

        cuda_out = _capture("cuda")
        assert "moved to" in cuda_out, f"Non-MPS target should still emit the CPU-fallback info log, got: {cuda_out}"


class TestApplyForwardHook:
    def test_preserves_wrapped_function_metadata(self):
        from diffusers.utils.accelerate_utils import apply_forward_hook

        @apply_forward_hook
        def example(self):
            """Example method docstring."""

        assert example.__name__ == "example"
        assert example.__doc__ == "Example method docstring."

    def test_align_devices_hook_encode_decode_and_nested_forward(self):
        from accelerate.hooks import AlignDevicesHook, add_hook_to_module

        from diffusers import AutoencoderKL

        vae = AutoencoderKL(
            in_channels=3,
            out_channels=3,
            down_block_types=("DownEncoderBlock2D",),
            up_block_types=("UpDecoderBlock2D",),
            block_out_channels=(8,),
            layers_per_block=1,
            latent_channels=4,
            norm_num_groups=4,
        ).eval()

        events = []

        class RecordingAlignHook(AlignDevicesHook):
            def pre_forward(self, module, *args, **kwargs):
                res = super().pre_forward(module, *args, **kwargs)
                events.append(("pre", self.input_device))
                return res

            def post_forward(self, module, output):
                events.append(("post", self.input_device))
                return super().post_forward(module, output)

        hook = RecordingAlignHook(execution_device=torch.device("cpu"), io_same_device=True)
        add_hook_to_module(vae, hook)

        x = torch.randn(1, 3, 16, 16)
        enc_out = vae.encode(x)
        assert enc_out.latent_dist.mean.device == torch.device("cpu")
        assert hook.input_device is None
        assert events == [("pre", torch.device("cpu")), ("post", torch.device("cpu"))]

        events.clear()
        z = enc_out.latent_dist.mode()
        dec_out = vae.decode(z)
        assert dec_out.sample.device == torch.device("cpu")
        assert hook.input_device is None
        assert events == [("pre", torch.device("cpu")), ("post", torch.device("cpu"))]

        # Nested `vae(x)` calls `self.encode` and `self.decode`; artificially seed a sentinel
        # `input_device` to verify inner `apply_forward_hook` calls restore the outer `input_device`.
        events.clear()

        class OuterSentinelAlignHook(AlignDevicesHook):
            def pre_forward(self, module, *args, **kwargs):
                if self.input_device is None:
                    self.input_device = torch.device("meta")
                    return args, kwargs
                return super().pre_forward(module, *args, **kwargs)

            def post_forward(self, module, output):
                events.append(("post", self.input_device))
                if self.input_device == torch.device("meta"):
                    self.input_device = None
                    return output
                return super().post_forward(module, output)

        vae._hf_hook = OuterSentinelAlignHook(execution_device=torch.device("cpu"), io_same_device=True)
        full_out = vae(x)
        assert full_out.sample.shape == x.shape
        # Inner encode and decode saw "cpu", while the outer forward retained its "meta" sentinel!
        assert events == [
            ("post", torch.device("cpu")),
            ("post", torch.device("cpu")),
            ("post", torch.device("meta")),
        ]

    def test_distribution_to_methods(self):
        from diffusers.models.autoencoders.autoencoder_kl_minimax_h3_audio import (
            MiniMaxH3AudioDiagonalGaussianDistribution,
        )
        from diffusers.models.autoencoders.autoencoder_oobleck import OobleckDiagonalGaussianDistribution
        from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution, IdentityDistribution

        params = torch.zeros(1, 8, 4, 4, dtype=torch.float32)
        diag = DiagonalGaussianDistribution(params).to(dtype=torch.float16)
        assert diag.mean.dtype == torch.float16 and diag.std.dtype == torch.float16

        ident = IdentityDistribution(params).to(dtype=torch.float16)
        assert ident.mode().dtype == torch.float16

        audio_dist = MiniMaxH3AudioDiagonalGaussianDistribution(
            torch.zeros(1, 4, 8, dtype=torch.float32), torch.zeros(1, 4, 8, dtype=torch.float32)
        ).to(dtype=torch.float16)
        assert audio_dist.mean.dtype == torch.float16 and audio_dist.std.dtype == torch.float16

        oobleck_dist = OobleckDiagonalGaussianDistribution(torch.zeros(1, 8, 4, dtype=torch.float32)).to(
            dtype=torch.float16
        )
        assert oobleck_dist.mean.dtype == torch.float16 and oobleck_dist.std.dtype == torch.float16


class TestHybridAutoBalancedDeviceMap:
    def test_balanced_skips_passed_components_and_merges_hf_device_map(self, tmp_path, monkeypatch):
        from diffusers import AutoencoderKL, DDIMScheduler, DDIMPipeline, UNet2DModel
        from diffusers.pipelines import pipeline_loading_utils

        unet = UNet2DModel(
            sample_size=16,
            in_channels=3,
            out_channels=3,
            layers_per_block=1,
            block_out_channels=(8, 16),
            down_block_types=("DownBlock2D", "DownBlock2D"),
            up_block_types=("UpBlock2D", "UpBlock2D"),
            norm_num_groups=4,
        )
        scheduler = DDIMScheduler()
        pipe = DDIMPipeline(unet=unet, scheduler=scheduler)
        pipe_dir = tmp_path / "ddim_pipe"
        pipe.save_pretrained(pipe_dir)

        vae = AutoencoderKL(
            in_channels=3,
            out_channels=3,
            down_block_types=("DownEncoderBlock2D",),
            up_block_types=("UpDecoderBlock2D",),
            block_out_channels=(8,),
            layers_per_block=1,
            latent_channels=4,
            norm_num_groups=4,
        )
        vae_dir = pipe_dir / "vae"
        vae.save_pretrained(vae_dir)

        # Simulate GPU 0 nearly full (because `unet` was already sharded there) and GPU 1 mostly free.
        monkeypatch.setattr(
            pipeline_loading_utils,
            "get_max_memory",
            lambda max_memory=None: {0: 1024, 1: 100 * 1024 * 1024},
        )
        assigned = pipeline_loading_utils._get_final_device_map(
            device_map="balanced",
            pipeline_class=DDIMPipeline,
            passed_class_obj={"unet": unet},
            init_dict={"unet": ("diffusers", "UNet2DModel"), "vae": ("diffusers", "AutoencoderKL")},
            library="diffusers",
            max_memory=None,
            dtype=torch.float32,
            cached_folder=str(pipe_dir),
            local_files_only=True,
        )
        assert "unet" not in assigned
        assert assigned == {"vae": 1}

        pre_sharded_unet = UNet2DModel.from_pretrained(pipe_dir / "unet")
        pre_sharded_unet.hf_device_map = {"conv_in": 0, "conv_out": 1}
        monkeypatch.setattr(
            pipeline_loading_utils,
            "get_max_memory",
            lambda max_memory=None: {},
        )
        loaded_pipe = DDIMPipeline.from_pretrained(
            pipe_dir,
            unet=pre_sharded_unet,
            device_map="balanced",
            local_files_only=True,
        )
        assert loaded_pipe.hf_device_map == {"unet": {"conv_in": 0, "conv_out": 1}}


class TestTorchDeviceBackend:
    """Tests for :class:`diffusers.utils.torch_utils.TorchDeviceBackend` on the CPU backend."""

    def test_module_resolves_from_str_and_torch_device(self):
        assert TorchDeviceBackend("cpu").module is torch.cpu, "str device type should resolve to torch.cpu"
        assert TorchDeviceBackend(torch.device("cpu")).module is torch.cpu, "torch.device should resolve to torch.cpu"
        assert TorchDeviceBackend("cuda:1").module is torch.cuda, "device index should be ignored for the module"

    def test_get_device_matches_torch_accelerator(self):
        expected = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
        assert get_device() == expected, "get_device() should report what torch.accelerator reports"

    def test_default_device_is_the_detected_accelerator(self):
        backend = TorchDeviceBackend()
        assert backend.device == torch.device(get_device()), "no-arg backend should target get_device()"
        assert backend.module is getattr(torch, get_device()), "module should be the torch namespace of that device"

    def test_unknown_backend_raises_instead_of_falling_back_to_cuda(self):
        with pytest.raises(RuntimeError, match="does not have a corresponding module"):
            TorchDeviceBackend("privateuseone")

    def test_cpu_operations_without_a_caching_allocator(self):
        empty_device_cache("cpu")
        backend = TorchDeviceBackend("cpu")
        backend.empty_cache()
        backend.manual_seed(1234)
        assert torch.initial_seed() == 1234, "cpu manual_seed should fall back to torch.manual_seed"

    def test_function_style_backend_helpers_on_cpu(self):
        torch_utils.backend_manual_seed("cpu", 0)
        torch_utils.backend_synchronize("cpu")
        torch_utils.backend_empty_cache("cpu")
        assert isinstance(torch_utils.backend_device_count("cpu"), int)
        assert torch_utils.backend_supports_training("cpu") is True
        assert torch_utils.backend_supports_training("mps") is False

    def test_unsupported_operations_raise_naming_the_backend(self):
        backend = TorchDeviceBackend("cpu")
        with pytest.raises(NotImplementedError, match="torch.cpu"):
            backend.mem_get_info()
        assert backend.Stream is torch.cpu.Stream, "undefined attributes forward to the backend module"
        backend.synchronize()
        with pytest.raises(AttributeError, match="Stream"):
            TorchDeviceBackend("mps").Stream()
        with CaptureLogger(torch_utils.logger) as cl:
            backend.reset_peak_memory_stats()
            assert backend.max_memory_allocated() == 0, "cpu keeps no memory statistics"
        assert "no memory statistics" in cl.out, f"no-op memory calls should warn, got: {cl.out}"

    def test_memory_statistics_on_the_host_accelerator(self):
        if get_device() == "cpu":
            pytest.skip("memory statistics need an accelerator")
        backend = TorchDeviceBackend()
        backend.reset_peak_memory_stats()
        assert backend.max_memory_allocated() >= 0


# Copied from https://github.com/huggingface/transformers/blob/main/tests/utils/test_expectations.py
class TestExpectations:
    def test_expectations(self):
        expectations = Expectations(
            {
                (None, None): 1,
                ("cuda", 8): 2,
                ("cuda", 7): 3,
                ("rocm", 8): 4,
                ("rocm", None): 5,
                ("cpu", None): 6,
                ("xpu", 3): 7,
            }
        )

        def check(value, key):
            assert expectations.find_expectation(key) == value

        # npu has no matches so should find default expectation
        check(1, ("npu", None))
        check(7, ("xpu", 3))
        check(2, ("cuda", 8))
        check(3, ("cuda", 7))
        check(4, ("rocm", 9))
        check(4, ("rocm", None))
        check(2, ("cuda", 2))

        expectations = Expectations({("cuda", 8): 1})
        with pytest.raises(ValueError):
            expectations.find_expectation(("xpu", None))


def parse_flag_from_env(key, default=False):
    try:
        value = os.environ[key]
    except KeyError:
        # KEY isn't set, default to `default`.
        _value = default
    else:
        # KEY is set, convert it to True or False.
        try:
            _value = str_to_bool(value)
        except ValueError:
            # More values are supported, but let's keep the message simple.
            raise ValueError(f"If set, {key} must be yes or no.")
    return _value


_run_staging = parse_flag_from_env("HUGGINGFACE_CO_STAGING", default=False)


def is_staging_test(test_case):
    """
    Decorator marking a test as a staging test.

    Those tests will run using the staging environment of huggingface.co instead of the real model hub.
    """
    if not _run_staging:
        return pytest.mark.skip("test is staging test")(test_case)
    else:
        return pytest.mark.is_staging_test()(test_case)
