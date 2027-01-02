from io import BytesIO

import pytest
import pytest_asyncio

pytestmark = pytest.mark.asyncio
from PIL import Image


@pytest_asyncio.fixture
async def view_client(aiohttp_client, tmp_path, monkeypatch):
    from comfy.cli_args import args
    monkeypatch.setattr(args, 'cpu', True)
    import asyncio
    import folder_paths
    from app.assets.manager import NoAssets
    from server import PromptServer

    monkeypatch.setattr(args, 'front_end_root', str(tmp_path))
    monkeypatch.setattr(folder_paths, 'output_directory', str(tmp_path))
    server = PromptServer(asyncio.get_running_loop(), NoAssets(args))
    server.app.add_routes([route for route in server.routes if route.path == '/view'])
    return await aiohttp_client(server.app)


@pytest.mark.parametrize('size,kind,dimensions', [
    ((32, 24), 'webp', (32, 24)),
    ((256, 192), 'webp', (128, 96)),
    ((32, 24), 'jpeg', (32, 24)),
])
async def test_resize_with_explicit_preview_format(view_client, tmp_path, size, kind, dimensions):
    Image.new('RGB', size, 'red').save(tmp_path / 'image.png')
    response = await view_client.get('/view', params={'filename': 'image.png', 'res': '128', 'preview': f'{kind};45'})
    assert response.status == 200
    assert response.content_type == f'image/{kind}'
    with Image.open(BytesIO(await response.read())) as preview:
        assert preview.size == dimensions


async def test_resize_combination_preserves_legacy_webp_file_conversion(view_client, tmp_path):
    Image.new('RGB', (32, 24), 'red').save(tmp_path / 'image.webp', 'WEBP')
    response = await view_client.get('/view', params={'filename': 'image.webp', 'res': '128', 'preview': 'jpeg;45'})
    assert response.status == 200
    assert response.content_type == 'image/jpeg'


@pytest.mark.parametrize('kind', ['high_bit_depth', 'decode_limit'])
async def test_resize_does_not_transcode_declined_png(view_client, tmp_path, monkeypatch, kind):
    from app import view_thumbnails

    path = tmp_path / 'image.png'
    if kind == 'high_bit_depth':
        Image.new('I;16', (256, 192), 32768).save(path)
    else:
        Image.new('RGB', (256, 192), 'red').save(path)
        monkeypatch.setattr(view_thumbnails, 'MAX_DECODE_PIXELS', 1)

    response = await view_client.get('/view', params={'filename': path.name, 'res': '128', 'preview': 'webp'})
    assert response.status == 200
    assert response.content_type == 'image/png'
    assert await response.read() == path.read_bytes()


async def test_resize_preserves_hdr_gain_map_jpeg(view_client, tmp_path):
    path = tmp_path / 'hdr.jpg'
    Image.new('RGB', (256, 192), 'red').save(path)
    jpeg = path.read_bytes()
    xmp = b'http://ns.adobe.com/xap/1.0/\0<rdf:Description hdrgm:Version="1.0"/>'
    original = jpeg[:2] + b'\xff\xe1' + (len(xmp) + 2).to_bytes(2, 'big') + xmp + jpeg[2:]
    path.write_bytes(original)

    response = await view_client.get('/view', params={'filename': path.name, 'res': '128', 'preview': 'webp'})
    assert response.status == 200
    assert response.content_type == 'image/jpeg'
    assert await response.read() == original


async def test_explicit_preview_quality_varies_the_representation(view_client, tmp_path):
    with Image.effect_noise((320, 256), 80).convert('RGB') as image:
        image.save(tmp_path / 'detail.png')

    params = {'filename': 'detail.png', 'res': '128', 'preview': 'jpeg;20'}
    low = await view_client.get('/view', params=params)
    low_body = await low.read()
    high = await view_client.get('/view', params={**params, 'preview': 'jpeg;90'})
    high_body = await high.read()
    assert low.content_type == high.content_type == 'image/jpeg'
    assert len(low_body) < len(high_body)
    assert low.headers['ETag'] != high.headers['ETag']
