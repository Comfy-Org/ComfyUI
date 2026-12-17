import argparse
import asyncio
import os
import tempfile
from importlib.metadata import PackageNotFoundError
from types import SimpleNamespace
from unittest.mock import Mock, patch, mock_open

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from requests.exceptions import HTTPError

from app.frontend_management import (
    AssetTreeResource,
    FrontendManager,
    FrontEndProvider,
    RELEASES_PER_PAGE,
    REQUEST_TIMEOUT,
    Release,
    trusted_asset_locations,
)
from comfy.cli_args import DEFAULT_VERSION_STRING


@pytest.fixture
def mock_releases():
    return [
        Release(
            id=1,
            tag_name="1.0.0",
            name="Release 1.0.0",
            prerelease=False,
            created_at="2022-01-01T00:00:00Z",
            published_at="2022-01-01T00:00:00Z",
            body="Release notes for 1.0.0",
            assets=[{"name": "dist.zip", "url": "https://example.com/dist.zip"}],
        ),
        Release(
            id=2,
            tag_name="v2.0.0",
            name="Release 2.0.0",
            prerelease=False,
            created_at="2022-02-01T00:00:00Z",
            published_at="2022-02-01T00:00:00Z",
            body="Release notes for 2.0.0",
            assets=[{"name": "dist.zip", "url": "https://example.com/dist.zip"}],
        ),
    ]


@pytest.fixture
def mock_github(mock_releases):
    """Serve release lookups by tag from mock_releases and record the requested URLs."""
    releases_by_tag = {release["tag_name"]: release for release in mock_releases}
    requested_urls = []

    def fake_get(url, timeout=None):
        requested_urls.append(url)
        release = releases_by_tag.get(url.rsplit("/", 1)[-1])
        return SimpleNamespace(
            status_code=200 if release else 404,
            json=lambda: release,
            raise_for_status=lambda: None,
        )

    with patch("app.frontend_management.requests.get", side_effect=fake_get):
        yield requested_urls


@pytest.fixture
def mock_provider(mock_releases, mock_github):
    provider = FrontEndProvider(
        owner="test-owner",
        repo="test-repo",
    )
    provider.latest_release = mock_releases[1]
    FrontendManager.PROVIDERS = [provider]
    return provider


@pytest.fixture(autouse=True)
def no_network():
    """Fail any GitHub request a test did not mock, so the unit tests never hit the network."""

    def refuse(url, *args, **kwargs):
        raise AssertionError(f"unexpected network request to {url}")

    with patch("app.frontend_management.requests.get", side_effect=refuse):
        yield


@pytest.fixture(autouse=True)
def clear_cache():
    import utils.install_util
    import app.frontend_management

    utils.install_util.PACKAGE_VERSIONS = {}
    app.frontend_management.COMFY_PACKAGE_VERSIONS = []


def test_get_release(mock_provider, mock_releases, mock_github):
    release = mock_provider.get_release("2.0.0")

    assert release == mock_releases[1]
    assert mock_github == ["https://api.github.com/repos/test-owner/test-repo/releases/tags/v2.0.0"]


def test_get_release_without_v_prefix_tag(mock_provider, mock_releases, mock_github):
    release = mock_provider.get_release("1.0.0")

    assert release == mock_releases[0]
    assert mock_github == [
        "https://api.github.com/repos/test-owner/test-repo/releases/tags/v1.0.0",
        "https://api.github.com/repos/test-owner/test-repo/releases/tags/1.0.0",
    ]


def test_get_release_rate_limited(mock_provider):
    response = Mock(status_code=403)
    response.raise_for_status.side_effect = HTTPError("403 rate limit exceeded")
    with patch("app.frontend_management.requests.get", return_value=response) as mock_get:
        with pytest.raises(HTTPError):
            mock_provider.get_release("2.0.0")
    mock_get.assert_called_once()


def _release_page(releases, next_url=None):
    return SimpleNamespace(
        status_code=200,
        json=lambda: releases,
        raise_for_status=lambda: None,
        links={"next": {"url": next_url}} if next_url else {},
    )


def _prerelease(tag):
    return Release(
        id=3,
        tag_name=tag,
        name=tag,
        prerelease=True,
        created_at="2022-03-01T00:00:00Z",
        published_at="2022-03-01T00:00:00Z",
        body="",
        assets=[{"name": "dist.zip", "url": "https://example.com/dist.zip"}],
    )


def test_get_release_prerelease_stops_at_first_page(mock_releases):
    provider = FrontEndProvider(owner="test-owner", repo="test-repo")
    first_page = [_prerelease("v3.0.0-rc1"), *mock_releases, _prerelease("v2.5.0-rc1")]
    # side_effect with one page: a second request raises StopIteration instead of looping forever.
    with patch(
        "app.frontend_management.requests.get",
        side_effect=[_release_page(first_page, next_url=f"{provider.release_url}?page=2")],
    ) as mock_get:
        release = provider.get_release("prerelease")

    assert release["tag_name"] == "v3.0.0-rc1"
    assert [call.args[0] for call in mock_get.call_args_list] == [provider.release_url]


def test_get_release_prerelease_pages_until_found(mock_releases):
    provider = FrontEndProvider(owner="test-owner", repo="test-repo")
    page2_url = f"{provider.release_url}?page=2"
    pages = {
        provider.release_url: _release_page(mock_releases, next_url=page2_url),
        page2_url: _release_page([_prerelease("v1.5.0-rc1")], next_url=f"{provider.release_url}?page=3"),
    }
    def fake_get(url, timeout=None):
        assert url in pages, f"unexpected request to {url}"
        return pages[url]

    with patch("app.frontend_management.requests.get", side_effect=fake_get) as mock_get:
        release = provider.get_release("prerelease")

    assert release["tag_name"] == "v1.5.0-rc1"
    assert [call.args[0] for call in mock_get.call_args_list] == [provider.release_url, page2_url]


def test_get_release_prerelease_none_found(mock_releases):
    provider = FrontEndProvider(owner="test-owner", repo="test-repo")
    with patch("app.frontend_management.requests.get", return_value=_release_page(mock_releases)):
        with pytest.raises(ValueError, match="No usable pre-release"):
            provider.get_release("prerelease")


def test_get_release_prerelease_reuses_fetched_release_list(mock_releases):
    provider = FrontEndProvider(owner="test-owner", repo="test-repo")
    provider.all_releases = [*mock_releases, _prerelease("v1.5.0-rc1")]

    # The autouse no_network guard fails the test if this makes a request.
    assert provider.get_release("prerelease")["tag_name"] == "v1.5.0-rc1"


def test_all_releases_collects_every_page(mock_releases):
    provider = FrontEndProvider(owner="test-owner", repo="test-repo")
    page2_url = f"{provider.release_url}?page=2"
    pages = {
        provider.release_url: _release_page(mock_releases[:1], next_url=page2_url),
        page2_url: _release_page(mock_releases[1:]),
    }
    with patch("app.frontend_management.requests.get", side_effect=lambda url, timeout=None: pages[url]):
        assert provider.all_releases == mock_releases


def test_get_release_latest(mock_provider, mock_releases):
    version = "latest"
    release = mock_provider.get_release(version)
    assert release == mock_releases[1]


def test_get_release_invalid_version(mock_provider):
    version = "invalid"
    with pytest.raises(ValueError):
        mock_provider.get_release(version)


def test_init_frontend_default():
    version_string = DEFAULT_VERSION_STRING
    frontend_path = FrontendManager.init_frontend(version_string)
    assert frontend_path == FrontendManager.default_frontend_path()


def test_init_frontend_invalid_version(mock_github):
    version_string = "test-owner/test-repo@1.100.99"
    with pytest.raises(ValueError):
        FrontendManager.init_frontend_unsafe(version_string)


def test_init_frontend_invalid_provider():
    version_string = "invalid/invalid@latest"
    response = Mock(status_code=404)
    response.raise_for_status.side_effect = HTTPError("404 Not Found")
    with patch("app.frontend_management.requests.get", return_value=response) as mock_get:
        with pytest.raises(HTTPError):
            FrontendManager.init_frontend_unsafe(version_string)
    mock_get.assert_called_once()
    assert mock_get.call_args.args[0] == "https://api.github.com/repos/invalid/invalid/releases/latest"


@pytest.fixture
def mock_os_functions():
    with (
        patch("app.frontend_management.os.makedirs") as mock_makedirs,
        patch("app.frontend_management.os.listdir") as mock_listdir,
        patch("app.frontend_management.os.rmdir") as mock_rmdir,
    ):
        mock_listdir.return_value = []  # Simulate empty directory
        yield mock_makedirs, mock_listdir, mock_rmdir


@pytest.fixture
def mock_download():
    with patch("app.frontend_management.download_release_asset_zip") as mock:
        mock.side_effect = Exception("Download failed")  # Simulate download failure
        yield mock


def test_finally_block(mock_os_functions, mock_download, mock_provider):
    # Arrange
    mock_makedirs, mock_listdir, mock_rmdir = mock_os_functions
    version_string = "test-owner/test-repo@1.0.0"

    # Act & Assert
    with pytest.raises(Exception):
        FrontendManager.init_frontend_unsafe(version_string, mock_provider)

    # Assert
    mock_makedirs.assert_called_once()
    mock_download.assert_called_once()
    mock_listdir.assert_called_once()
    mock_rmdir.assert_called_once()


@pytest.mark.parametrize("version", ["1.0.0", "v1.0.0"])
def test_init_frontend_uses_cached_version(tmp_path, version):
    cached = tmp_path / "test-owner_test-repo" / "1.0.0"
    cached.mkdir(parents=True)

    with (
        patch.object(FrontendManager, "CUSTOM_FRONTENDS_ROOT", str(tmp_path)),
        patch.object(FrontEndProvider, "get_release", side_effect=HTTPError("403 rate limit exceeded")),
        patch.object(FrontendManager, "default_frontend_path", return_value="/default/path"),
    ):
        frontend_path = FrontendManager.init_frontend(f"test-owner/test-repo@{version}")

    assert frontend_path == str(cached)


def test_parse_version_string():
    version_string = "owner/repo@1.0.0"
    repo_owner, repo_name, version = FrontendManager.parse_version_string(
        version_string
    )
    assert repo_owner == "owner"
    assert repo_name == "repo"
    assert version == "1.0.0"


def test_parse_version_string_invalid():
    version_string = "invalid"
    with pytest.raises(argparse.ArgumentTypeError):
        FrontendManager.parse_version_string(version_string)


def test_init_frontend_default_with_mocks():
    # Arrange
    version_string = DEFAULT_VERSION_STRING

    # Act
    with (
        patch("app.frontend_management.check_comfy_packages_versions") as mock_check,
        patch.object(
            FrontendManager, "default_frontend_path", return_value="/mocked/path"
        ),
    ):
        frontend_path = FrontendManager.init_frontend(version_string)

    # Assert
    assert frontend_path == "/mocked/path"
    mock_check.assert_called_once()


def test_init_frontend_fallback_on_error():
    # Arrange
    version_string = "test-owner/test-repo@1.0.0"

    # Act
    with (
        patch.object(
            FrontendManager, "init_frontend_unsafe", side_effect=Exception("Test error")
        ),
        patch("app.frontend_management.check_comfy_packages_versions") as mock_check,
        patch.object(
            FrontendManager, "default_frontend_path", return_value="/default/path"
        ),
    ):
        frontend_path = FrontendManager.init_frontend(version_string)

    # Assert
    assert frontend_path == "/default/path"
    mock_check.assert_called_once()


def test_get_frontend_version():
    # Arrange
    expected_version = "1.25.0"
    mock_requirements_content = """torch
torchsde
comfyui-frontend-package==1.25.0
other-package==1.0.0
numpy"""

    # Act
    with patch("builtins.open", mock_open(read_data=mock_requirements_content)):
        version = FrontendManager.get_required_frontend_version()

    # Assert
    assert version == expected_version


def test_get_frontend_version_invalid_semver():
    # Arrange
    mock_requirements_content = """torch
torchsde
comfyui-frontend-package==1.29.3.75
other-package==1.0.0
numpy"""

    # Act
    with patch("builtins.open", mock_open(read_data=mock_requirements_content)):
        version = FrontendManager.get_required_frontend_version()

    # Assert
    assert version is None


def test_get_templates_version():
    # Arrange
    expected_version = "0.1.41"
    mock_requirements_content = """torch
torchsde
comfyui-frontend-package==1.25.0
comfyui-workflow-templates==0.1.41
other-package==1.0.0
numpy"""

    # Act
    with patch("builtins.open", mock_open(read_data=mock_requirements_content)):
        version = FrontendManager.get_required_templates_version()

    # Assert
    assert version == expected_version


def test_get_templates_version_not_found():
    # Arrange
    mock_requirements_content = """torch
torchsde
comfyui-frontend-package==1.25.0
other-package==1.0.0
numpy"""

    # Act
    with patch("builtins.open", mock_open(read_data=mock_requirements_content)):
        version = FrontendManager.get_required_templates_version()

    # Assert
    assert version is None


def test_get_templates_version_invalid_semver():
    # Arrange
    mock_requirements_content = """torch
torchsde
comfyui-workflow-templates==1.0.0.beta
other-package==1.0.0
numpy"""

    # Act
    with patch("builtins.open", mock_open(read_data=mock_requirements_content)):
        version = FrontendManager.get_required_templates_version()

    # Assert
    assert version is None


def test_get_installed_templates_version():
    # Arrange
    expected_version = "0.1.40"

    # Act
    with patch("app.frontend_management.version", return_value=expected_version):
        version = FrontendManager.get_installed_templates_version()

    # Assert
    assert version == expected_version


def test_get_installed_templates_version_not_installed():
    # Act
    with patch(
        "app.frontend_management.version", side_effect=Exception("Package not found")
    ):
        version = FrontendManager.get_installed_templates_version()

    # Assert
    assert version is None


def test_template_asset_map_skips_missing_assets():
    template_entries = [
        SimpleNamespace(
            template_id="example",
            assets=[
                SimpleNamespace(filename="example.json"),
                SimpleNamespace(filename="preview.webp"),
            ],
        )
    ]

    def get_asset_path(template_id, filename):
        if filename == "preview.webp":
            raise FileNotFoundError
        return f"/templates/{filename}"

    with (
        patch(
            "comfyui_workflow_templates.iter_templates",
            return_value=template_entries,
        ),
        patch(
            "comfyui_workflow_templates.get_asset_path",
            side_effect=get_asset_path,
        ),
    ):
        asset_map = FrontendManager.template_asset_map()

    assert asset_map == {"example.json": "/templates/example.json"}


def test_served_version_of_a_downloaded_frontend():
    root = FrontendManager.CUSTOM_FRONTENDS_ROOT
    assert FrontendManager.served_version(f"{root}/Comfy-Org_ComfyUI_frontend/1.59.0") == "1.59.0"
    assert FrontendManager.served_version(f"{root}/comfy-org_comfyui_frontend/1.57.0") == "1.57.0"


def test_served_version_ignores_other_downloaded_frontends():
    root = FrontendManager.CUSTOM_FRONTENDS_ROOT
    assert FrontendManager.served_version(f"{root}/someone_ComfyUI_frontend/1.2.3") is None


def test_served_version_of_the_default_frontend():
    with patch.object(FrontendManager, "_package_frontend_path", return_value="/site/static"):
        with patch("app.frontend_management.version", return_value="1.57.6") as installed:
            assert FrontendManager.served_version("/site/static") == "1.57.6"
    installed.assert_called_once_with("comfyui-frontend-package")


def test_served_version_does_not_exit_without_the_frontend_package():
    with patch.object(FrontendManager, "_package_frontend_path", return_value=None):
        with patch.object(FrontendManager, "default_frontend_path", side_effect=SystemExit(-1)):
            assert FrontendManager.served_version("/some/other/frontend") is None


def test_served_version_does_not_exit_when_the_frontend_package_fails_to_import():
    real_import = __import__

    def broken_import(name, *args, **kwargs):
        if name == "comfyui_frontend_package":
            raise ImportError("broken install")
        return real_import(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=broken_import):
        assert FrontendManager.served_version("/some/other/frontend") is None


def test_served_version_survives_a_frontend_package_that_raises_on_import():
    # Not an ImportError: a broken install can raise anything on import.
    with patch.object(FrontendManager, "_package_frontend_path", side_effect=SyntaxError("broken install")):
        assert FrontendManager.served_version("/some/other/frontend") is None


def test_served_version_is_unknown_when_the_package_metadata_is_missing():
    with patch.object(FrontendManager, "_package_frontend_path", return_value="/site/static"):
        with patch("app.frontend_management.version", side_effect=PackageNotFoundError("comfyui-frontend-package")):
            assert FrontendManager.served_version("/site/static") is None


def test_served_version_logs_an_unexpected_metadata_error(caplog):
    with patch.object(FrontendManager, "_package_frontend_path", return_value="/site/static"):
        with patch("app.frontend_management.version", side_effect=ValueError("bad metadata")):
            with caplog.at_level("WARNING"):
                assert FrontendManager.served_version("/site/static") is None
    assert "bad metadata" in caplog.text


def test_serves_bundled_only_for_the_package_frontend():
    with patch.object(FrontendManager, "_package_frontend_path", return_value="/site/static"):
        assert FrontendManager.serves_bundled("/site/static") is True
        assert FrontendManager.serves_bundled(f"{FrontendManager.CUSTOM_FRONTENDS_ROOT}/Comfy-Org_ComfyUI_frontend/1.59.0") is False
    with patch.object(FrontendManager, "_package_frontend_path", side_effect=SyntaxError("broken install")):
        assert FrontendManager.serves_bundled("/site/static") is False



def test_prerelease_skips_releases_without_a_frontend(mock_releases):
    provider = FrontEndProvider(owner="test-owner", repo="test-repo")
    screenshots = {**_prerelease("evidence/pr-1"), "assets": [{"name": "shot.png", "url": "https://example.com/shot.png"}]}
    no_assets = {k: v for k, v in _prerelease("v2.1.0-rc1").items() if k != "assets"}
    page = [screenshots, no_assets, *mock_releases, _prerelease("v2.0.0-rc1")]
    with patch(
        "app.frontend_management.requests.get",
        side_effect=[_release_page(page, next_url=f"{provider.release_url}?page=2")],
    ) as mock_get:
        assert provider.get_release("prerelease")["tag_name"] == "v2.0.0-rc1"
    mock_get.assert_called_once_with(provider.release_url, timeout=REQUEST_TIMEOUT)


def test_prerelease_is_not_picked_from_older_pages(mock_releases):
    provider = FrontEndProvider(owner="test-owner", repo="test-repo")
    stable_page = (mock_releases * 30)[:RELEASES_PER_PAGE]
    # side_effect with one page: a second request raises StopIteration.
    with patch(
        "app.frontend_management.requests.get",
        side_effect=[_release_page(stable_page, next_url=f"{provider.release_url}?page=2")],
    ) as mock_get:
        with pytest.raises(ValueError, match="No usable pre-release"):
            provider.get_release("prerelease")
    mock_get.assert_called_once_with(provider.release_url, timeout=REQUEST_TIMEOUT)


def test_default_frontend_path_resolves_install_symlinks(tmp_path):
    """Package managers that symlink the install site (uv's symlink link mode
    points site-packages entries at a cache that may live on another drive)
    left the static route rooted behind a symlink, and aiohttp's web.static
    refuses to follow symlinks inside the served tree by design — so every
    static asset 404'd (issue #17190)."""
    real_static = tmp_path / "cache" / "static"
    real_static.mkdir(parents=True)
    site = tmp_path / "site-packages" / "comfyui_frontend_package"
    site.parent.mkdir(parents=True)
    try:
        os.symlink(real_static.parent, site)
    except OSError:
        pytest.skip("creating symlinks requires privileges on this platform")

    with patch("importlib.resources.files", return_value=site):
        path = FrontendManager.default_frontend_path()

    assert path == os.path.realpath(str(real_static))


def test_trusted_asset_locations_are_per_link_not_per_directory(tmp_path):
    """The walk trusts exactly what the install shipped: a file link trusts
    its target file (not the directory that file lives in), a directory link
    trusts the target directory (not its parent)."""
    cache = tmp_path / "cache" / "static"
    shared = tmp_path / "shared" / "assets"
    cache.mkdir(parents=True)
    shared.mkdir(parents=True)
    (cache / "index.html").write_text("installed")
    (shared / "app.js").write_text("vendored")
    served = tmp_path / "site-packages" / "comfyui_frontend_package" / "static"
    served.mkdir(parents=True)
    try:
        os.symlink(cache / "index.html", served / "index.html")
        os.symlink(shared, served / "assets")
    except OSError:
        pytest.skip("creating symlinks requires privileges on this platform")

    dirs, files = trusted_asset_locations(str(served))
    real_dirs = {os.path.realpath(d) for d in dirs}
    real_files = {os.path.realpath(f) for f in files}
    assert os.path.realpath(served) in real_dirs
    # the per-file link: the exact target is trusted, its directory is not
    assert os.path.realpath(cache / "index.html") in real_files
    assert os.path.realpath(cache) not in real_dirs
    # the directory link: the target directory itself, not its parent
    assert os.path.realpath(shared) in real_dirs
    assert os.path.realpath(shared.parent) not in real_dirs
    # a plain tree trusts nothing new
    plain = tmp_path / "plain"
    plain.mkdir()
    (plain / "index.html").write_text("plain")
    plain_dirs, plain_files = trusted_asset_locations(str(plain))
    assert {os.path.realpath(d) for d in plain_dirs} == {os.path.realpath(plain)}
    assert plain_files == ()


def test_the_resource_serves_installed_targets_and_refuses_later_links():
    """The containment decisions of AssetTreeResource, driven directly - no
    symlinks needed, so every platform runs them.

    The trusted locations are what a uv install leaves: per-file links into
    a cache (exact targets) and one directory link. Everything else -
    including a later link into the very directory the install links to -
    is refused.
    """
    from pathlib import Path

    from aiohttp import web

    from app.frontend_management import AssetTreeResource

    base = Path(tempfile.mkdtemp(prefix="asset_tree_resource_"))
    served = base / "site-packages" / "comfyui_frontend_package" / "static"
    served.mkdir(parents=True)
    (served / "index.html").write_text("<html>plain</html>")
    resource = AssetTreeResource("", str(served))
    # what the walk would have collected for the uv layout, injected: the
    # exact file targets of the install's own links, and one directory link
    cache = base / "cache" / "static"
    shared = base / "shared" / "assets"
    for path in (cache, shared):
        path.mkdir(parents=True)
    (cache / "index.html").write_text("<html>installed</html>")
    (cache / "private.txt").write_text("not shipped")
    (shared / "app.js").write_text("vendored")
    resource._trusted_dirs = (Path(os.path.realpath(served)), Path(os.path.realpath(shared)))
    resource._trusted_files = frozenset({Path(os.path.realpath(cache / "index.html"))})

    def resolution(path):
        try:
            return resource._resolve_path_to_response(path)
        except web.HTTPException as e:
            return e

    # an installed asset, reached through its link, is served
    assert isinstance(resolution(cache / "index.html"), web.FileResponse)
    # a plain in-tree file is served
    assert isinstance(resolution(served / "index.html"), web.FileResponse)
    # a directory link's target serves the files inside it
    assert isinstance(resolution(shared / "app.js"), web.FileResponse)
    # a link planted after the walk, pointing outside the install, is refused
    assert isinstance(resolution(base / "secret.txt"), web.HTTPNotFound)
    # ...including one pointing INTO the directory the install links to:
    # trust is per link, so a file the install did not ship is not served
    assert isinstance(resolution(cache / "private.txt"), web.HTTPNotFound)
    assert isinstance(resolution(shared.parent / "secret.txt"), web.HTTPNotFound)
    # a URI that walks out of the route resolves outside and is refused
    assert isinstance(resolution(served / ".." / "secret.txt"), web.HTTPNotFound)
    # a missing file is a 404, a directory a 403 (show_index is off)
    assert isinstance(resolution(served / "nope.js"), web.HTTPNotFound)
    assert isinstance(resolution(served), web.HTTPForbidden)


def test_the_root_resource_is_registered_and_served(tmp_path):
    """A root-mounted resource: register_resource (a StaticResource is not
    a route definition) and the EMPTY prefix - a '/' prefix builds
    _prefix2 == '//' and matches no URL."""
    app = web.Application()
    served = tmp_path / "static"
    served.mkdir()
    (served / "index.html").write_text("<html>root</html>")
    app.router.register_resource(AssetTreeResource("", str(served)))

    async def run():
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            index = await client.get("/index.html")
            assert index.status == 200
            assert "root" in await index.text()
        finally:
            await client.close()

    asyncio.run(run())


def test_symlinked_static_files_are_served(tmp_path):
    """The uv symlink layout links individual FILES, not only directories
    (uv 0.9.0's linker creates per-file symlinks), so the assets sit behind
    links out of a real route root and every one of them 404'd under the
    default containment. The route serves the install tree's own links, and
    still refuses a link created LATER pointing anywhere else (issue #17190).
    """
    cache = tmp_path / "cache"
    real_static = cache / "static"
    (real_static / "assets").mkdir(parents=True)
    (cache / "secret.txt").write_text("outside")
    (tmp_path / "site-packages" / "secret.txt").parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / "site-packages" / "secret.txt").write_text("outside")
    (real_static / "index.html").write_text("<html>real index</html>")
    (real_static / "assets" / "app.js").write_text("console.log(1)")

    # the served tree: a real directory whose files are links into the cache
    served = tmp_path / "site-packages" / "comfyui_frontend_package" / "static"
    served.mkdir(parents=True)
    (served / "assets").mkdir()
    try:
        os.symlink(real_static / "index.html", served / "index.html")
        os.symlink(real_static / "assets" / "app.js", served / "assets" / "app.js")
    except OSError:
        pytest.skip("creating symlinks requires privileges on this platform")
    # the resource walks the tree once at construction: these two links are
    # the install's own, the ones planted below are not
    resource = AssetTreeResource("", str(served))
    os.symlink(cache / "secret.txt", served / "leak.txt")
    # a link into the very directory the install links out of, to a file the
    # install never shipped: per-link trust refuses it too
    (real_static / "private.txt").write_text("not shipped")
    os.symlink(real_static / "private.txt", served / "private.txt")

    app = web.Application()
    app.router.register_resource(resource)

    async def run():
        client = TestClient(TestServer(app))
        await client.start_server()
        try:
            index = await client.get("/index.html")
            assert index.status == 200
            assert "real index" in await index.text()
            inside = await client.get("/assets/app.js")
            assert inside.status == 200
            # a link planted after the walk, pointing outside the install,
            # is refused exactly as aiohttp's default would refuse it.
            leak = await client.get("/leak.txt")
            assert leak.status == 404
            assert (await leak.text()) != "outside"
            # ...and so is a link into the install's own cache directory,
            # to a file the install did not ship.
            private = await client.get("/private.txt")
            assert private.status == 404
            assert (await private.text()) != "not shipped"
            # ...and a URI that walks out of the route is refused. The
            # sentinel at served.parent makes the refusal meaningful: an
            # escaped read would find a file and answer 200.
            escape = await client.get("/../secret.txt")
            assert escape.status == 404
            assert (await escape.text()) != "outside"
        finally:
            await client.close()

    asyncio.run(run())
