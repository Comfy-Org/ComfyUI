from unittest.mock import Mock, call, patch

import comfy.memory_management
import comfy.utils


def test_model_trange_keeps_standard_tqdm_start_time():
    pbar = Mock()
    pbar.start_t = 10.0
    pbar.update.side_effect = [True, None]
    update = pbar.update

    with patch.object(comfy.memory_management, "aimdo_enabled", True), \
         patch.object(comfy.utils, "trange", return_value=pbar):
        result = comfy.utils.model_trange(2)
        returns = [result.update(), result.update()]

    assert result.start_t == 10.0
    assert result.set_postfix_str.call_args_list == [
        call("  Model Initializing ...  "),
        call(" Model Initialization complete!  "),
        call(""),
    ]
    assert update.call_count == 2
    assert returns == [True, None]
