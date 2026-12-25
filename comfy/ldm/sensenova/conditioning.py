from bisect import bisect_left

import torch


IMAGE_CONTEXT_ID = 151669
IMAGE_START_ID = 151670
IMAGE_END_ID = 151671
IM_START_ID = 151644
IM_END_ID = 151645
THINK_START_ID = 151667
THINK_END_ID = 151668
THINK_SUFFIX_IDS = (271, IMAGE_START_ID)
USER_ID = 872
ASSISTANT_ID = 77091
NEWLINE_ID = 198
IMAGE_LABEL_ID = 1906
HYPHEN_ID = 12
DIGIT_ZERO_ID = 15
COLON_ID = 25
MERGED_PATCH_SIZE = 32


def preprocess_reference(image):
    if image.ndim == 3:
        image = image.unsqueeze(0)
    image = image[:, :, :, :3].movedim(-1, 1).float()
    if image.shape[1] == 0:
        image = image.new_zeros((image.shape[0], 3, *image.shape[-2:]))
    elif image.shape[1] < 3:
        repeats = (3 + image.shape[1] - 1) // image.shape[1]
        image = image.repeat(1, repeats, 1, 1)[:, :3]
    mean = image.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
    std = image.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
    return (image - mean) / std


def split_reference_batches(images):
    references = []
    for image in images:
        if image.ndim == 3:
            image = image.unsqueeze(0)
        references.extend(image[index : index + 1] for index in range(image.shape[0]))
    return references


def preprocess_references(images):
    return [preprocess_reference(image) for image in split_reference_batches(images)]


def reference_grid(height, width, patch_size):
    return (
        max(1, (height + patch_size - 1) // patch_size),
        max(1, (width + patch_size - 1) // patch_size),
    )


def image_token_mask(input_ids, *, starts_in_image=False):
    # Image-control IDs generated outside an image block remain text embeddings.
    positions = torch.arange(input_ids.shape[-1], device=input_ids.device)
    starts = torch.where(input_ids == IMAGE_START_ID, positions, -1).cummax(dim=-1).values
    if starts_in_image:
        starts = starts.clamp_min(0)
    ends = torch.where(input_ids == IMAGE_END_ID, positions, -1).cummax(dim=-1).values
    return (input_ids == IMAGE_CONTEXT_ID) & (starts > ends)


def prepare_prefix_inputs(
    input_ids, reference_images, patch_size, dtype, *,
    image_only=False, expand_images=True, generated_start=None,
):
    reference_images = preprocess_references(reference_images) if reference_images else []
    reference_grids = [
        reference_grid(image.shape[-2], image.shape[-1], patch_size)
        for image in reference_images
    ]
    if reference_images and expand_images:
        input_ids = condition_input_ids(input_ids, reference_grids, image_only=image_only)
    values = input_ids[0].tolist()
    image_slots = []
    in_image = False
    for token in values:
        if token == IMAGE_START_ID:
            in_image = True
        elif token == IMAGE_END_ID:
            in_image = False
        image_slots.append(token == IMAGE_CONTEXT_ID and in_image)
    text_start = len(values) if generated_start is None else generated_start
    expected_slots = sum(height * width for height, width in reference_grids)
    actual_slots = sum(
        token == IMAGE_CONTEXT_ID and (index < text_start or image_slots[index])
        for index, token in enumerate(values)
    )
    if actual_slots != expected_slots:
        raise ValueError(
            f"SenseNova prefix has {actual_slots} image context tokens, "
            f"but reference images require {expected_slots}."
        )
    starts = [index for index, token in enumerate(values) if token == IMAGE_START_ID]
    ends = [
        index for index, token in enumerate(values)
        if token == IMAGE_END_ID and (index < text_start or (index > 0 and image_slots[index - 1]))
    ]
    if starts and starts[-1] == len(values) - 1:
        starts.pop()
    if len(starts) != len(reference_grids) or len(ends) != len(reference_grids):
        raise ValueError("SenseNova prefix image blocks do not match its reference images.")
    for index, (start, end, (height, width)) in enumerate(zip(starts, ends, reference_grids), 1):
        if values[start + 1:end] != [IMAGE_CONTEXT_ID] * (height * width):
            raise ValueError(
                f"SenseNova prefix image block {index}: reference images "
                f"require {height * width} contiguous image context tokens."
            )
    if not reference_images:
        return input_ids, None, None, None
    indexes = thw_indexes(input_ids, reference_grids)
    return input_ids, reference_images, indexes, block_causal_mask(indexes, dtype=dtype)


def _image_tokens(token_height, token_width):
    return (
        [IMAGE_START_ID]
        + [IMAGE_CONTEXT_ID] * (token_height * token_width)
        + [IMAGE_END_ID]
    )


def expand_interleave_inputs(input_ids, reference_images, image_only, *, multi_turn=False, strip_role_newline=None):
    references = split_reference_batches(reference_images or [])
    if references:
        reference_grids = [
            reference_grid(image.shape[-3], image.shape[-2], MERGED_PATCH_SIZE)
            for image in references
        ]
        input_ids = condition_input_ids(
            input_ids,
            reference_grids,
            image_only=image_only,
            append_image_start=multi_turn,
            image_labels=False,
            multi_turn=multi_turn,
            strip_role_newline=strip_role_newline,
        )
    return input_ids, references


def prepare_interleave_image(latent_samples):
    if latent_samples.ndim != 4 or latent_samples.shape[0] != 1:
        raise ValueError("SenseNova interleave requires one BCHW latent image per stage.")
    if latent_samples.shape[1] != 3:
        raise ValueError("SenseNova interleave requires a three-channel RGB pixel latent from KSampler.")

    image = (latent_samples * 0.5 + 0.5).movedim(1, -1)
    token_height, token_width = reference_grid(*latent_samples.shape[-2:], MERGED_PATCH_SIZE)
    return [IMAGE_CONTEXT_ID] * (token_height * token_width) + [IMAGE_END_ID], image


def _image_label_tokens(index):
    digits = (DIGIT_ZERO_ID + int(digit) for digit in str(index + 1))
    return (IMAGE_LABEL_ID, HYPHEN_ID, *digits, COLON_ID)


def _user_message_start(values):
    for index in range(len(values) - 1):
        if values[index] == IM_START_ID and values[index + 1] == USER_ID:
            return index
    return None


def _separate_user_newline(values, start, strip_role_newline):
    # BPE can merge the role delimiter with leading whitespace in the instruction.
    if values[start] != NEWLINE_ID:
        end = next((i for i in range(start, len(values)) if values[i] in (IM_END_ID, IMAGE_START_ID)), len(values))
        if strip_role_newline is None:
            from comfy.text_encoders.sensenova import SenseNovaTokenizer
            strip_role_newline = SenseNovaTokenizer().strip_role_newline
        values[start:end] = [NEWLINE_ID, *strip_role_newline(values[start:end])]


def condition_input_ids(
    input_ids, reference_grids, image_only=False, append_image_start=True, image_labels=True, *,
    multi_turn=False, strip_role_newline=None,
):
    image_blocks = [_image_tokens(height, width) for height, width in reference_grids]
    if image_only:
        values = (
            [IM_START_ID, USER_ID, NEWLINE_ID]
            + [token for block in image_blocks for token in block]
            + [
                IM_END_ID,
                NEWLINE_ID,
                IM_START_ID,
                ASSISTANT_ID,
                NEWLINE_ID,
            ]
            + ([IMAGE_START_ID] if append_image_start else [])
        )
        return torch.tensor([values], dtype=torch.long, device=input_ids.device)

    values = input_ids[0].tolist()
    user_start = _user_message_start(values) if multi_turn else None
    if user_start is not None:
        _separate_user_newline(values, user_start + 2, strip_role_newline)
        insert_at = user_start + 3
    else:
        starts = [index for index, value in enumerate(values) if value == IM_START_ID]
        insert_at = starts[1] + 3 if len(starts) > 1 else len(values)
    inserted = []
    for index, block in enumerate(image_blocks):
        if image_labels and len(image_blocks) > 1:
            inserted.extend(_image_label_tokens(index))
        inserted.extend(block)
        if not multi_turn:
            inserted.append(NEWLINE_ID)
    values[insert_at:insert_at] = inserted
    return torch.tensor([values], dtype=torch.long, device=input_ids.device)


def thw_indexes(input_ids, reference_grids, *, starts_in_image=False, start_time=0):
    values = input_ids[0]
    image_start_shift = torch.cat(
        (
            torch.tensor([int(starts_in_image)], dtype=torch.long, device=values.device),
            (values == IMAGE_START_ID).long(),
        )
    )[:-1]
    selected = image_token_mask(input_ids, starts_in_image=starts_in_image)[0]
    not_image = (~selected).long()
    time_indexes = (image_start_shift + not_image).cumsum(0) - 1 + start_time
    height_indexes = torch.zeros_like(time_indexes)
    width_indexes = torch.zeros_like(time_indexes)
    height_positions = []
    width_positions = []
    for token_height, token_width in reference_grids:
        positions = torch.arange(
            token_height * token_width, dtype=torch.long, device=values.device
        )
        height_positions.append(positions // token_width)
        width_positions.append(positions % token_width)
    if height_positions:
        height_indexes[selected] = torch.cat(height_positions)
        width_indexes[selected] = torch.cat(width_positions)
    return torch.stack((time_indexes, height_indexes, width_indexes)).unsqueeze(0)


def block_causal_mask(time_indexes, dtype=torch.float32):
    values = time_indexes[0, 0]
    length = values.shape[0]
    same_block = values[:, None] == values[None, :]
    positions = torch.arange(length, device=values.device)
    causal = positions[None, :] <= positions[:, None]
    allowed = same_block | causal
    mask = torch.zeros((1, 1, length, length), dtype=dtype, device=values.device)
    return mask.masked_fill_(~allowed[None, None], float("-inf"))


def multi_turn_suffix_ids(turn_ids, image_tokens, *, image_only=False):
    if image_only:
        next_turn = [
            IM_START_ID,
            USER_ID,
            NEWLINE_ID,
            IM_END_ID,
            NEWLINE_ID,
            IM_START_ID,
            ASSISTANT_ID,
            NEWLINE_ID,
            IMAGE_START_ID,
        ]
    else:
        values = turn_ids[0].tolist()
        next_turn = values[_user_message_start(values):]
    return turn_ids.new_tensor([*image_tokens, IM_END_ID, NEWLINE_ID, *next_turn]).unsqueeze(0)


def prepare_incremental_prefix_inputs(
    suffix_ids, reference_images, patch_size, dtype, *, past_length, start_time
):
    references = preprocess_references(reference_images) if reference_images else []
    reference_grids = [
        reference_grid(image.shape[-2], image.shape[-1], patch_size)
        for image in references
    ]
    starts_in_image = bool(suffix_ids.shape[1] and int(suffix_ids[0, 0]) == IMAGE_CONTEXT_ID)
    indexes = thw_indexes(
        suffix_ids, reference_grids, starts_in_image=starts_in_image, start_time=start_time
    )
    mask = torch.nn.functional.pad(block_causal_mask(indexes, dtype=dtype), (past_length, 0))
    return suffix_ids, references or None, indexes, mask


MULTI_TURN_MAX_IMAGES = 8


def window_multi_turn_history(input_ids, references, max_images=MULTI_TURN_MAX_IMAGES, *, strip_role_newline=None):
    """Pin the seed and replay the most recent completed edit turns with the current instruction."""
    if max_images is None or max_images <= 0 or len(references) <= max_images:
        return None

    values = input_ids[0].tolist()
    user_starts = [
        i for i in range(len(values) - 1)
        if values[i] == IM_START_ID and values[i + 1] == USER_ID
    ]
    if len(user_starts) < 2:
        return None

    first_content = user_starts[0] + 3
    pinned_seed = first_content < user_starts[1] and values[first_content] == IMAGE_START_ID
    image_ends = [
        i for i in range(1, len(values))
        if values[i] == IMAGE_END_ID and values[i - 1] == IMAGE_CONTEXT_ID
    ]
    if len(image_ends) != len(references):
        return None

    # Evict whole turns. The seed and current turn's references always stay, even if they alone exceed the budget.
    for suffix_start in user_starts[1:]:
        first_ref = bisect_left(image_ends, suffix_start)
        if len(references) - first_ref + int(pinned_seed) <= max_images:
            break
    suffix_refs = references[first_ref:]
    if pinned_seed:
        prefix_end = image_ends[0] + 1
        # The opening tag, all image patches, and the closing tag occupy three time positions.
        prefix_time = first_content + 3
        suffix_start += 2
        if values[suffix_start] == NEWLINE_ID:
            suffix_ids = input_ids[:, suffix_start + 1:]
        else:
            _separate_user_newline(values, suffix_start, strip_role_newline)
            suffix_ids = input_ids.new_tensor([values[suffix_start + 1:]])
        windowed_refs = [references[0], *suffix_refs]
    else:
        prefix_end = user_starts[0]
        prefix_time = prefix_end
        suffix_ids = input_ids[:, suffix_start:]
        windowed_refs = suffix_refs

    windowed_ids = torch.cat((input_ids[:, :prefix_end], suffix_ids), dim=1)
    return windowed_ids, windowed_refs, prefix_end, suffix_ids, suffix_refs, prefix_time
