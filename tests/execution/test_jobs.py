"""Unit tests for comfy_execution/jobs.py"""

import pytest

from comfy_execution import jobs
from comfy_execution.jobs import (
    JobStatus,
    is_previewable,
    normalize_queue_item,
    normalize_history_item,
    normalize_output_item,
    normalize_outputs,
    get_all_jobs,
    get_job_create_times,
    get_outputs_summary,
    count_previewable_outputs,
    apply_sorting,
    has_3d_extension,
    validate_job_id,
)


class TestValidateJobId:
    """validate_job_id guards job creation: POST /prompt rejects ids it raises on."""

    def test_canonical_form_passes_through(self):
        cid = "a1b2c3d4-e5f6-7a89-b0c1-d2e3f4a5b6c7"
        assert validate_job_id(cid) == cid

    @pytest.mark.parametrize(
        "variant",
        [
            "A1B2C3D4-E5F6-7A89-B0C1-D2E3F4A5B6C7",          # uppercase
            "{a1b2c3d4-e5f6-7a89-b0c1-d2e3f4a5b6c7}",        # braced
            "urn:uuid:a1b2c3d4-e5f6-7a89-b0c1-d2e3f4a5b6c7",  # URN
            "a1b2c3d4e5f67a89b0c1d2e3f4a5b6c7",              # bare hex
            " a1b2c3d4-e5f6-7a89-b0c1-d2e3f4a5b6c7 ",        # padded
        ],
    )
    def test_non_canonical_spellings_rejected(self, variant):
        # uuid.UUID parses all of these, but accepting them would silently
        # rewrite the client's id (history keys, websocket events, and
        # /interrupt matching all match the stored form exactly).
        with pytest.raises(ValueError):
            validate_job_id(variant)

    @pytest.mark.parametrize(
        "bad",
        ["", "not-a-uuid", "prompt-123", "a1b2c3d4-e5f6-7a89-b0c1", "None"],
    )
    def test_non_uuid_strings_rejected(self, bad):
        with pytest.raises(ValueError):
            validate_job_id(bad)

    @pytest.mark.parametrize("bad", [123, 1.5, True, None, ["a"], {"id": "x"}])
    def test_non_strings_rejected(self, bad):
        # uuid.UUID raises AttributeError/TypeError on non-strings; the helper
        # must normalize those to ValueError so callers need one except clause.
        with pytest.raises(ValueError):
            validate_job_id(bad)


class TestJobStatus:
    """Test JobStatus constants."""

    def test_status_values(self):
        """Status constants should have expected string values."""
        assert JobStatus.PENDING == 'pending'
        assert JobStatus.IN_PROGRESS == 'in_progress'
        assert JobStatus.COMPLETED == 'completed'
        assert JobStatus.FAILED == 'failed'
        assert JobStatus.CANCELLED == 'cancelled'

    def test_all_contains_all_statuses(self):
        """ALL should contain all status values."""
        assert JobStatus.PENDING in JobStatus.ALL
        assert JobStatus.IN_PROGRESS in JobStatus.ALL
        assert JobStatus.COMPLETED in JobStatus.ALL
        assert JobStatus.FAILED in JobStatus.ALL
        assert JobStatus.CANCELLED in JobStatus.ALL
        assert len(JobStatus.ALL) == 5


class TestIsPreviewable:
    """Unit tests for is_previewable()"""

    def test_previewable_media_types(self):
        """Images, video, audio, 3d, text media types should be previewable."""
        for media_type in ['images', 'video', 'audio', '3d', 'text']:
            assert is_previewable(media_type, {}) is True

    def test_non_previewable_media_types(self):
        """Other media types should not be previewable."""
        for media_type in ['latents', 'metadata', 'files']:
            assert is_previewable(media_type, {}) is False

    def test_3d_extensions_previewable(self):
        """3D file extensions should be previewable regardless of media_type."""
        for ext in ['.obj', '.fbx', '.gltf', '.glb', '.usdz']:
            item = {'filename': f'model{ext}'}
            assert is_previewable('files', item) is True

    def test_3d_extensions_case_insensitive(self):
        """3D extension check should be case insensitive."""
        item = {'filename': 'MODEL.GLB'}
        assert is_previewable('files', item) is True

    def test_video_format_previewable(self):
        """Items with video/ format should be previewable."""
        item = {'format': 'video/mp4'}
        assert is_previewable('files', item) is True

    def test_audio_format_previewable(self):
        """Items with audio/ format should be previewable."""
        item = {'format': 'audio/wav'}
        assert is_previewable('files', item) is True

    def test_other_format_not_previewable(self):
        """Items with other format should not be previewable."""
        item = {'format': 'application/json'}
        assert is_previewable('files', item) is False


class TestGetOutputsSummary:
    """Unit tests for get_outputs_summary()"""

    def test_empty_outputs(self):
        """Empty outputs should return 0 count and None preview."""
        count, preview = get_outputs_summary({})
        assert count == 0
        assert preview is None

    def test_counts_across_multiple_nodes(self):
        """Outputs from multiple nodes should all be counted."""
        outputs = {
            'node1': {'images': [{'filename': 'a.png', 'type': 'output'}]},
            'node2': {'images': [{'filename': 'b.png', 'type': 'output'}]},
            'node3': {'images': [
                {'filename': 'c.png', 'type': 'output'},
                {'filename': 'd.png', 'type': 'output'}
            ]}
        }
        count, preview = get_outputs_summary(outputs)
        assert count == 4

    def test_skips_animated_key_and_non_list_values(self):
        """The 'animated' key and non-list values should be skipped."""
        outputs = {
            'node1': {
                'images': [{'filename': 'test.png', 'type': 'output'}],
                'animated': [True],  # Should skip due to key name
                'metadata': 'string',  # Should skip due to non-list
                'count': 42  # Should skip due to non-list
            }
        }
        count, preview = get_outputs_summary(outputs)
        assert count == 1

    def test_preview_prefers_type_output(self):
        """Items with type='output' should be preferred for preview."""
        outputs = {
            'node1': {
                'images': [
                    {'filename': 'temp.png', 'type': 'temp'},
                    {'filename': 'output.png', 'type': 'output'}
                ]
            }
        }
        count, preview = get_outputs_summary(outputs)
        assert count == 2
        assert preview['filename'] == 'output.png'

    def test_preview_fallback_when_no_output_type(self):
        """If no type='output', should use first previewable."""
        outputs = {
            'node1': {
                'images': [
                    {'filename': 'temp1.png', 'type': 'temp'},
                    {'filename': 'temp2.png', 'type': 'temp'}
                ]
            }
        }
        count, preview = get_outputs_summary(outputs)
        assert preview['filename'] == 'temp1.png'

    def test_non_previewable_media_types_counted_but_no_preview(self):
        """Non-previewable media types should be counted but not used as preview."""
        outputs = {
            'node1': {
                'latents': [
                    {'filename': 'latent1.safetensors'},
                    {'filename': 'latent2.safetensors'}
                ]
            }
        }
        count, preview = get_outputs_summary(outputs)
        assert count == 2
        assert preview is None

    def test_previewable_media_types(self):
        """Images, video, and audio media types should be previewable."""
        for media_type in ['images', 'video', 'audio']:
            outputs = {
                'node1': {
                    media_type: [{'filename': 'test.file', 'type': 'output'}]
                }
            }
            count, preview = get_outputs_summary(outputs)
            assert preview is not None, f"{media_type} should be previewable"

    def test_3d_files_previewable(self):
        """3D file extensions should be previewable."""
        for ext in ['.obj', '.fbx', '.gltf', '.glb', '.usdz']:
            outputs = {
                'node1': {
                    'files': [{'filename': f'model{ext}', 'type': 'output'}]
                }
            }
            count, preview = get_outputs_summary(outputs)
            assert preview is not None, f"3D file {ext} should be previewable"

    def test_format_mime_type_previewable(self):
        """Files with video/ or audio/ format should be previewable."""
        for fmt in ['video/x-custom', 'audio/x-custom']:
            outputs = {
                'node1': {
                    'files': [{'filename': 'file.custom', 'format': fmt, 'type': 'output'}]
                }
            }
            count, preview = get_outputs_summary(outputs)
            assert preview is not None, f"Format {fmt} should be previewable"

    def test_preview_enriched_with_node_metadata(self):
        """Preview should include nodeId, mediaType, and original fields."""
        outputs = {
            'node123': {
                'images': [{'filename': 'test.png', 'type': 'output', 'subfolder': 'outputs'}]
            }
        }
        count, preview = get_outputs_summary(outputs)
        assert preview['nodeId'] == 'node123'
        assert preview['mediaType'] == 'images'
        assert preview['subfolder'] == 'outputs'

    def test_string_3d_filename_creates_preview(self):
        """String items with 3D extensions should synthesize a preview (Preview3D node output).
        Only the .glb counts — nulls and non-file strings are excluded."""
        outputs = {
            'node1': {
                'result': ['preview3d_abc123.glb', None, None]
            }
        }
        count, preview = get_outputs_summary(outputs)
        assert count == 1
        assert preview is not None
        assert preview['filename'] == 'preview3d_abc123.glb'
        assert preview['mediaType'] == '3d'
        assert preview['nodeId'] == 'node1'
        assert preview['type'] == 'output'

    def test_string_non_3d_filename_no_preview(self):
        """String items without 3D extensions should not create a preview."""
        outputs = {
            'node1': {
                'result': ['data.json', None]
            }
        }
        count, preview = get_outputs_summary(outputs)
        assert count == 0
        assert preview is None

    def test_string_3d_filename_used_as_fallback(self):
        """String 3D preview should be used when no dict items are previewable."""
        outputs = {
            'node1': {
                'latents': [{'filename': 'latent.safetensors'}],
            },
            'node2': {
                'result': ['model.glb', None]
            }
        }
        count, preview = get_outputs_summary(outputs)
        assert preview is not None
        assert preview['filename'] == 'model.glb'
        assert preview['mediaType'] == '3d'

    def test_media_preview_preferred_over_text(self):
        """A visual output wins the preview even when a text node is iterated
        first (regression: text could mask a later temp/preview image)."""
        outputs = {
            'text_node': {'text': ['a caption']},
            'image_node': {'images': [{'filename': 'preview.png', 'type': 'temp'}]},
        }
        count, preview = get_outputs_summary(outputs)
        # Text is preview-only metadata and not counted; only the image counts.
        assert count == 1
        assert preview['filename'] == 'preview.png'
        assert preview['mediaType'] == 'images'

    def test_text_used_as_preview_when_no_media(self):
        """Text is the preview only when the job produced no media output."""
        outputs = {
            'text_node': {'text': ['hello world']},
        }
        count, preview = get_outputs_summary(outputs)
        assert count == 0  # text entries are not counted as outputs
        assert preview['mediaType'] == 'text'
        assert preview['content'] == 'hello world'

    def test_media_preview_preferred_over_saved_text_file(self):
        """A visual output wins the preview over a saved text file (SaveText),
        even a temp/preview image iterated after the text node."""
        outputs = {
            'save_text': {
                'text': ['the text'],
                'files': [{'filename': 'ComfyUI_00001.txt', 'subfolder': '', 'type': 'output'}],
            },
            'preview_image': {'images': [{'filename': 'preview.png', 'type': 'temp'}]},
        }
        count, preview = get_outputs_summary(outputs)
        assert count == 2  # the .txt file and the image; raw text is metadata
        assert preview['filename'] == 'preview.png'
        assert preview['mediaType'] == 'images'

    def test_saved_media_preferred_over_saved_text_file(self):
        outputs = {
            'save_text': {
                'text': ['the text'],
                'files': [{'filename': 'ComfyUI_00001.txt', 'subfolder': '', 'type': 'output'}],
            },
            'save_image': {'images': [{'filename': 'result.png', 'type': 'output'}]},
        }
        count, preview = get_outputs_summary(outputs)
        assert count == 2
        assert preview['filename'] == 'result.png'

    def test_mime_format_file_preferred_over_saved_text_file(self):
        """Custom-node outputs previewable via MIME format (e.g. VHS videos
        under arbitrary keys) rank as visual media, above saved text files."""
        outputs = {
            'save_text': {
                'files': [{'filename': 'notes.md', 'subfolder': '', 'type': 'output'}],
            },
            'video_node': {
                'files': [{'filename': 'clip.webm', 'format': 'video/webm', 'type': 'output'}],
            },
        }
        count, preview = get_outputs_summary(outputs)
        assert count == 2
        assert preview['filename'] == 'clip.webm'


    def test_saved_text_file_preferred_over_raw_text(self):
        """With no media in the job, the saved text file (a real, counted
        output) is the preview rather than the raw text metadata."""
        outputs = {
            'save_text': {
                'text': ['the text'],
                'files': [{'filename': 'ComfyUI_00001.txt', 'subfolder': '', 'type': 'output'}],
            },
        }
        count, preview = get_outputs_summary(outputs)
        assert count == 1
        assert preview['filename'] == 'ComfyUI_00001.txt'
        assert preview['mediaType'] == 'files'


class TestCountPreviewableOutputs:
    """Unit tests for count_previewable_outputs()

    Kept separate from get_outputs_summary()'s outputs_count: the Media Assets
    badge should reflect only what the expanded asset view actually renders
    (previewable outputs), while outputs_count keeps counting every output
    item for other consumers.
    """

    def test_empty_outputs(self):
        assert count_previewable_outputs({}) == 0

    def test_previewable_outputs_all_counted(self):
        """When every output is previewable, the two counts should match."""
        outputs = {
            'node1': {'images': [{'filename': 'a.png', 'type': 'output'}]},
            'node2': {'images': [{'filename': 'b.png', 'type': 'output'}]},
        }
        outputs_count, _ = get_outputs_summary(outputs)
        assert count_previewable_outputs(outputs) == outputs_count == 2

    def test_save_latent_counted_but_not_previewable(self):
        """SaveLatent (nodes.py) emits a real saved file under the 'latents'
        media type: {'latents': [{'filename': '..._00001_.latent',
        'subfolder': '', 'type': 'output'}]}. It has no previewable media
        type, format, or extension, so it inflates outputs_count without
        ever rendering in the expanded asset view."""
        outputs = {
            'node1': {
                'images': [{'filename': 'ComfyUI_00001_.png', 'subfolder': '', 'type': 'output'}]
            },
            'node2': {
                'latents': [{'filename': 'ComfyUI_00001_.latent', 'subfolder': '', 'type': 'output'}]
            },
        }
        outputs_count, _ = get_outputs_summary(outputs)
        assert outputs_count == 2
        assert count_previewable_outputs(outputs) == 1

    def test_save_text_file_output_is_previewable_by_extension(self):
        """SaveText (comfy_extras/nodes_text.py) emits its saved file under a
        'files' media type via ui.SavedResult: {'files': [{'filename':
        '..._00001.txt', 'subfolder': ..., 'type': 'output'}]}. The .txt
        extension makes it previewable even though 'files' itself isn't a
        previewable media type."""
        outputs = {
            'node1': {
                'files': [{'filename': 'ComfyUI_00001.txt', 'subfolder': '', 'type': 'output'}]
            }
        }
        assert count_previewable_outputs(outputs) == 1

    def test_preview_any_text_tuple_not_counted(self):
        """PreviewAny (comfy_extras/nodes_preview_any.py) emits only
        {'text': (value,)} with no saved file. Since the value is a tuple,
        not a list, it is excluded from both outputs_count and
        previewable_outputs_count — matching get_outputs_summary()."""
        outputs = {
            'node1': {'text': ('some previewed value',)}
        }
        outputs_count, _ = get_outputs_summary(outputs)
        assert outputs_count == 0
        assert count_previewable_outputs(outputs) == 0

    def test_string_3d_filename_previewable(self):
        """String 3D filenames (e.g. Preview3D) normalize into a previewable
        item just like they do for outputs_count."""
        outputs = {
            'node1': {'result': ['preview3d_abc123.glb', None]}
        }
        assert count_previewable_outputs(outputs) == 1


class TestHas3DExtension:
    """Unit tests for has_3d_extension()"""

    def test_recognized_extensions(self):
        for ext in ['.obj', '.fbx', '.gltf', '.glb', '.usdz']:
            assert has_3d_extension(f'model{ext}') is True

    def test_case_insensitive(self):
        assert has_3d_extension('MODEL.GLB') is True
        assert has_3d_extension('Scene.GLTF') is True

    def test_non_3d_extensions(self):
        for name in ['photo.png', 'video.mp4', 'data.json', 'model']:
            assert has_3d_extension(name) is False


class TestApplySorting:
    """Unit tests for apply_sorting()"""

    def test_sort_by_create_time_desc(self):
        """Default sort by create_time descending."""
        jobs = [
            {'id': 'a', 'create_time': 100},
            {'id': 'b', 'create_time': 300},
            {'id': 'c', 'create_time': 200},
        ]
        result = apply_sorting(jobs, 'created_at', 'desc')
        assert [j['id'] for j in result] == ['b', 'c', 'a']

    def test_sort_by_create_time_asc(self):
        """Sort by create_time ascending."""
        jobs = [
            {'id': 'a', 'create_time': 100},
            {'id': 'b', 'create_time': 300},
            {'id': 'c', 'create_time': 200},
        ]
        result = apply_sorting(jobs, 'created_at', 'asc')
        assert [j['id'] for j in result] == ['a', 'c', 'b']

    def test_sort_by_execution_duration(self):
        """Sort by execution_duration should order by duration."""
        jobs = [
            {'id': 'a', 'create_time': 100, 'execution_start_time': 100, 'execution_end_time': 5100},  # 5s
            {'id': 'b', 'create_time': 300, 'execution_start_time': 300, 'execution_end_time': 1300},  # 1s
            {'id': 'c', 'create_time': 200, 'execution_start_time': 200, 'execution_end_time': 3200},  # 3s
        ]
        result = apply_sorting(jobs, 'execution_duration', 'desc')
        assert [j['id'] for j in result] == ['a', 'c', 'b']

    def test_sort_with_none_values(self):
        """Jobs with None values should sort as 0."""
        jobs = [
            {'id': 'a', 'create_time': 100, 'execution_start_time': 100, 'execution_end_time': 5100},
            {'id': 'b', 'create_time': 300, 'execution_start_time': None, 'execution_end_time': None},
            {'id': 'c', 'create_time': 200, 'execution_start_time': 200, 'execution_end_time': 3200},
        ]
        result = apply_sorting(jobs, 'execution_duration', 'asc')
        assert result[0]['id'] == 'b'  # None treated as 0, comes first


class TestGetAllJobs:
    @staticmethod
    def history_item(job_id, workflow_id, created, start, end, terminal):
        return {
            'prompt': (
                0, job_id, {},
                {'create_time': created, 'extra_pnginfo': {'workflow': {'id': workflow_id}}},
                [],
            ),
            'outputs': {'7': {'images': [
                {'filename': f'{job_id}.png', 'type': 'output', 'subfolder': ''}
            ]}},
            'status': {
                'status_str': 'success' if terminal == 'execution_success' else 'error',
                'messages': [
                    ('execution_start', {'timestamp': start}),
                    (terminal, {'timestamp': end}),
                ],
            },
        }

    @pytest.mark.parametrize(
        'statuses,workflow,sort_by,order,offset,limit,ids,total',
        [
            (None, None, 'created_at', 'desc', 0, 4,
             ['running', 'cancelled', 'first', 'second'], 6),
            (None, None, 'created_at', 'asc', 1, None,
             ['failed', 'first', 'second', 'cancelled', 'running'], 6),
            ([JobStatus.COMPLETED, JobStatus.CANCELLED], 'one', 'execution_duration',
             'desc', 1, 1, ['cancelled'], 3),
            ([JobStatus.FAILED], None, 'execution_duration', 'asc', 2, 1, [], 1),
            ([JobStatus.PENDING], None, 'created_at', 'desc', 0, 1, ['pending'], 1),
            ([], None, 'created_at', 'desc', 0, 1, [], 0),
        ],
    )
    def test_page_only_summarizes_returned_history(
        self, monkeypatch, statuses, workflow, sort_by, order, offset, limit, ids, total
    ):
        history = {
            'first': self.history_item('first', 'one', 5, 10, 30, 'execution_success'),
            'second': self.history_item('second', 'one', 5, 10, 20, 'execution_success'),
            'failed': self.history_item('failed', 'two', 2, 10, 100, 'execution_error'),
            'cancelled': self.history_item('cancelled', 'one', 6, 10, 25, 'execution_interrupted'),
        }
        running = [(4, 'running', {}, {'create_time': 7}, [])]
        queued = [(5, 'pending', {}, {'create_time': 1}, [])]
        expected = {
            **{job_id: normalize_history_item(job_id, item) for job_id, item in history.items()},
            'running': normalize_queue_item(running[0], JobStatus.IN_PROGRESS),
            'pending': normalize_queue_item(queued[0], JobStatus.PENDING),
        }

        calls = []
        summary = jobs.get_outputs_summary
        count = jobs.count_previewable_outputs

        def summarize(outputs):
            calls.append(('preview', outputs['7']['images'][0]['filename']))
            return summary(outputs)

        def count_previewable(outputs):
            calls.append(('count', outputs['7']['images'][0]['filename']))
            return count(outputs)

        monkeypatch.setattr(jobs, 'get_outputs_summary', summarize)
        monkeypatch.setattr(jobs, 'count_previewable_outputs', count_previewable)

        result, actual_total = get_all_jobs(
            running, queued, history, statuses, workflow, sort_by, order, limit, offset
        )

        assert actual_total == total
        assert result == [expected[job_id] for job_id in ids]
        assert calls == [
            (operation, f'{job_id}.png')
            for job_id in ids if job_id in history
            for operation in ('preview', 'count')
        ]


class TestGetJobCreateTimes:
    """get_job_create_times reads each job's create_time wherever the job still lives."""

    @staticmethod
    def queue_item(prompt_id, extra_data):
        return (1, prompt_id, {'nodes': {}}, extra_data, ['node1'])

    @pytest.mark.parametrize(
        "running, queued, history, expected",
        [
            ([], [], {'job-h': {'prompt': (1, 'job-h', {}, {'create_time': 1000}, [])}}, {'job-h': 1000}),
            ([('job-r', {'create_time': 2000})], [], {}, {'job-r': 2000}),
            ([], [('job-q', {'create_time': 3000})], {}, {'job-q': 3000}),
            ([('job-r', {})], [], {}, {}),
            ([], [], {'job-h': {'prompt': (1, 'job-h', {}, {'create_time': '1000'}, [])}}, {}),
            ([], [('job-other', {'create_time': 4000})], {}, {}),
        ],
        ids=["history", "running", "queued", "missing create_time", "non-integer create_time", "unrequested job"],
    )
    def test_reads_create_times_of_known_jobs(self, running, queued, history, expected):
        requested = ['job-h', 'job-r', 'job-q', 'job-gone']
        running_items = [self.queue_item(prompt_id, extra) for prompt_id, extra in running]
        queued_items = [self.queue_item(prompt_id, extra) for prompt_id, extra in queued]

        assert get_job_create_times(requested, running_items, queued_items, history) == expected


class TestNormalizeQueueItem:
    """Unit tests for normalize_queue_item()"""

    def test_basic_normalization(self):
        """Queue item should be normalized to job dict."""
        item = (
            10,  # priority/number
            'prompt-123',  # prompt_id
            {'nodes': {}},  # prompt
            {
                'create_time': 1234567890,
                'extra_pnginfo': {'workflow': {'id': 'workflow-abc'}}
            },  # extra_data
            ['node1'],  # outputs_to_execute
        )
        job = normalize_queue_item(item, JobStatus.PENDING)

        assert job['id'] == 'prompt-123'
        assert job['status'] == 'pending'
        assert job['priority'] == 10
        assert job['create_time'] == 1234567890
        assert 'execution_start_time' not in job
        assert 'execution_end_time' not in job
        assert 'execution_error' not in job
        assert 'preview_output' not in job
        assert job['outputs_count'] == 0
        assert job['previewable_outputs_count'] == 0
        assert job['workflow_id'] == 'workflow-abc'


class TestNormalizeHistoryItem:
    """Unit tests for normalize_history_item()"""

    def test_completed_job(self):
        """Completed history item should have correct status and times from messages."""
        history_item = {
            'prompt': (
                5,  # priority
                'prompt-456',
                {'nodes': {}},
                {
                    'create_time': 1234567890000,
                    'extra_pnginfo': {'workflow': {'id': 'workflow-xyz'}}
                },
                ['node1'],
            ),
            'status': {
                'status_str': 'success',
                'completed': True,
                'messages': [
                    ('execution_start', {'prompt_id': 'prompt-456', 'timestamp': 1234567890500}),
                    ('execution_success', {'prompt_id': 'prompt-456', 'timestamp': 1234567893000}),
                ]
            },
            'outputs': {},
        }
        job = normalize_history_item('prompt-456', history_item)

        assert job['id'] == 'prompt-456'
        assert job['status'] == 'completed'
        assert job['priority'] == 5
        assert job['execution_start_time'] == 1234567890500
        assert job['execution_end_time'] == 1234567893000
        assert job['workflow_id'] == 'workflow-xyz'

    def test_failed_job(self):
        """Failed history item should have failed status and error from messages."""
        history_item = {
            'prompt': (
                5,
                'prompt-789',
                {'nodes': {}},
                {'create_time': 1234567890000},
                ['node1'],
            ),
            'status': {
                'status_str': 'error',
                'completed': False,
                'messages': [
                    ('execution_start', {'prompt_id': 'prompt-789', 'timestamp': 1234567890500}),
                    ('execution_error', {
                        'prompt_id': 'prompt-789',
                        'node_id': '5',
                        'node_type': 'KSampler',
                        'exception_message': 'CUDA out of memory',
                        'exception_type': 'RuntimeError',
                        'traceback': ['Traceback...', 'RuntimeError: CUDA out of memory'],
                        'timestamp': 1234567891000,
                    })
                ]
            },
            'outputs': {},
        }

        job = normalize_history_item('prompt-789', history_item)
        assert job['status'] == 'failed'
        assert job['execution_start_time'] == 1234567890500
        assert job['execution_end_time'] == 1234567891000
        assert job['execution_error']['node_id'] == '5'
        assert job['execution_error']['node_type'] == 'KSampler'
        assert job['execution_error']['exception_message'] == 'CUDA out of memory'

    def test_cancelled_job(self):
        """Cancelled/interrupted history item should have cancelled status."""
        history_item = {
            'prompt': (
                5,
                'prompt-cancelled',
                {'nodes': {}},
                {'create_time': 1234567890000},
                ['node1'],
            ),
            'status': {
                'status_str': 'error',
                'completed': False,
                'messages': [
                    ('execution_start', {'prompt_id': 'prompt-cancelled', 'timestamp': 1234567890500}),
                    ('execution_interrupted', {
                        'prompt_id': 'prompt-cancelled',
                        'node_id': '5',
                        'node_type': 'KSampler',
                        'executed': ['1', '2', '3'],
                        'timestamp': 1234567891000,
                    })
                ]
            },
            'outputs': {},
        }

        job = normalize_history_item('prompt-cancelled', history_item)
        assert job['status'] == 'cancelled'
        assert job['execution_start_time'] == 1234567890500
        assert job['execution_end_time'] == 1234567891000
        # Cancelled jobs should not have execution_error set
        assert 'execution_error' not in job

    def test_include_outputs(self):
        """When include_outputs=True, should include full output data."""
        history_item = {
            'prompt': (
                5,
                'prompt-123',
                {'nodes': {'1': {}}},
                {'create_time': 1234567890, 'client_id': 'abc'},
                ['node1'],
            ),
            'status': {'status_str': 'success', 'completed': True, 'messages': []},
            'outputs': {'node1': {'images': [{'filename': 'test.png'}]}},
        }
        job = normalize_history_item('prompt-123', history_item, include_outputs=True)

        assert 'outputs' in job
        assert 'workflow' in job
        assert 'execution_status' in job
        assert job['outputs'] == {'node1': {'images': [{'filename': 'test.png'}]}}
        assert job['workflow'] == {
            'prompt': {'nodes': {'1': {}}},
            'extra_data': {'create_time': 1234567890, 'client_id': 'abc'},
        }

    def test_include_outputs_returns_execution_meta(self):
        """Detail view should expose each node's display node as execution_meta."""
        meta = {
            '15.0.0.3': {'node_id': '15.0.0.3', 'display_node': '15', 'parent_node': '15', 'real_node_id': '15'},
            '9': {'node_id': '9', 'display_node': '9', 'parent_node': None, 'real_node_id': '9'},
        }
        history_item = {
            'prompt': (5, 'prompt-meta', {}, {'create_time': 1234567890}, ['9']),
            'status': {'status_str': 'success', 'completed': True, 'messages': []},
            'outputs': {'9': {'images': [{'filename': 'a.png'}]}},
            'meta': meta,
        }

        detail = normalize_history_item('prompt-meta', history_item, include_outputs=True)
        summary = normalize_history_item('prompt-meta', history_item)

        assert detail['execution_meta'] == meta
        assert 'execution_meta' not in summary

    def test_include_outputs_without_meta(self):
        """History written before meta existed should still give an object."""
        history_item = {
            'prompt': (5, 'prompt-old', {}, {'create_time': 1234567890}, []),
            'status': {'status_str': 'success', 'completed': True, 'messages': []},
            'outputs': {},
        }

        job = normalize_history_item('prompt-old', history_item, include_outputs=True)

        assert job['execution_meta'] == {}

    def test_include_outputs_normalizes_3d_strings(self):
        """Detail view should transform string 3D filenames into file output dicts."""
        history_item = {
            'prompt': (
                5,
                'prompt-3d',
                {'nodes': {}},
                {'create_time': 1234567890},
                ['node1'],
            ),
            'status': {'status_str': 'success', 'completed': True, 'messages': []},
            'outputs': {
                'node1': {
                    'result': ['preview3d_abc123.glb', None, None]
                }
            },
        }
        job = normalize_history_item('prompt-3d', history_item, include_outputs=True)

        assert job['outputs_count'] == 1
        result_items = job['outputs']['node1']['result']
        assert len(result_items) == 1
        assert result_items[0] == {
            'filename': 'preview3d_abc123.glb',
            'type': 'output',
            'subfolder': '',
            'mediaType': '3d',
        }

    def test_include_outputs_preserves_dict_items(self):
        """Detail view normalization should pass dict items through unchanged."""
        history_item = {
            'prompt': (
                5,
                'prompt-img',
                {'nodes': {}},
                {'create_time': 1234567890},
                ['node1'],
            ),
            'status': {'status_str': 'success', 'completed': True, 'messages': []},
            'outputs': {
                'node1': {
                    'images': [
                        {'filename': 'photo.png', 'type': 'output', 'subfolder': ''},
                    ]
                }
            },
        }
        job = normalize_history_item('prompt-img', history_item, include_outputs=True)

        assert job['outputs_count'] == 1
        assert job['outputs']['node1']['images'] == [
            {'filename': 'photo.png', 'type': 'output', 'subfolder': ''},
        ]

    def test_previewable_outputs_count_excludes_non_previewable_outputs(self):
        """Regression test for the Media Assets badge overcount: a job with an
        image (SaveImage) and a SaveLatent output should report previewable_
        outputs_count == 1 while outputs_count == 2, so the frontend badge
        (once switched to previewable_outputs_count) matches what the
        expanded asset view actually renders."""
        history_item = {
            'prompt': (
                5,
                'prompt-mixed',
                {'nodes': {}},
                {'create_time': 1234567890},
                ['node1', 'node2'],
            ),
            'status': {'status_str': 'success', 'completed': True, 'messages': []},
            'outputs': {
                'node1': {
                    'images': [{'filename': 'ComfyUI_00001_.png', 'subfolder': '', 'type': 'output'}]
                },
                'node2': {
                    'latents': [{'filename': 'ComfyUI_00001_.latent', 'subfolder': '', 'type': 'output'}]
                },
            },
        }
        job = normalize_history_item('prompt-mixed', history_item)

        assert job['outputs_count'] == 2
        assert job['previewable_outputs_count'] == 1

    def test_previewable_outputs_count_zero_pruned_by_prune_dict(self):
        """A job with no outputs at all should still report both counts as 0,
        not omit the field (prune_dict only strips None, not 0)."""
        history_item = {
            'prompt': (
                5,
                'prompt-empty',
                {'nodes': {}},
                {'create_time': 1234567890},
                ['node1'],
            ),
            'status': {'status_str': 'success', 'completed': True, 'messages': []},
            'outputs': {},
        }
        job = normalize_history_item('prompt-empty', history_item)

        assert job['outputs_count'] == 0
        assert job['previewable_outputs_count'] == 0


class TestNormalizeOutputItem:
    """Unit tests for normalize_output_item()"""

    def test_none_returns_none(self):
        assert normalize_output_item(None) is None

    def test_string_3d_extension_synthesizes_dict(self):
        result = normalize_output_item('model.glb')
        assert result == {'filename': 'model.glb', 'type': 'output', 'subfolder': '', 'mediaType': '3d'}

    def test_string_non_3d_extension_returns_none(self):
        assert normalize_output_item('data.json') is None

    def test_string_no_extension_returns_none(self):
        assert normalize_output_item('camera_info_string') is None

    def test_dict_passes_through(self):
        item = {'filename': 'test.png', 'type': 'output'}
        assert normalize_output_item(item) is item

    def test_other_types_return_none(self):
        assert normalize_output_item(42) is None
        assert normalize_output_item(True) is None


class TestNormalizeOutputs:
    """Unit tests for normalize_outputs()"""

    def test_empty_outputs(self):
        assert normalize_outputs({}) == {}

    def test_dict_items_pass_through(self):
        outputs = {
            'node1': {
                'images': [{'filename': 'a.png', 'type': 'output'}],
            }
        }
        result = normalize_outputs(outputs)
        assert result == outputs

    def test_3d_string_synthesized(self):
        outputs = {
            'node1': {
                'result': ['model.glb', None, None],
            }
        }
        result = normalize_outputs(outputs)
        assert result == {
            'node1': {
                'result': [
                    {'filename': 'model.glb', 'type': 'output', 'subfolder': '', 'mediaType': '3d'},
                ],
            }
        }

    def test_animated_key_preserved(self):
        outputs = {
            'node1': {
                'images': [{'filename': 'a.png', 'type': 'output'}],
                'animated': [True],
            }
        }
        result = normalize_outputs(outputs)
        assert result['node1']['animated'] == [True]

    def test_non_dict_node_outputs_preserved(self):
        outputs = {'node1': 'unexpected_value'}
        result = normalize_outputs(outputs)
        assert result == {'node1': 'unexpected_value'}

    def test_none_items_filtered_but_other_types_preserved(self):
        outputs = {
            'node1': {
                'result': ['data.json', None, [1, 2, 3]],
            }
        }
        result = normalize_outputs(outputs)
        assert result == {
            'node1': {
                'result': ['data.json', [1, 2, 3]],
            }
        }
