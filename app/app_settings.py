import os
import json
from aiohttp import web
import logging
import stat
import tempfile


class AppSettings():
    def __init__(self, user_manager):
        self.user_manager = user_manager

    def get_settings(self, request):
        try:
            file = self.user_manager.get_request_user_filepath(
                request,
                "comfy.settings.json"
            )
        except KeyError as e:
            logging.error("User settings not found.")
            raise web.HTTPUnauthorized() from e
        if os.path.isfile(file):
            try:
                with open(file) as f:
                    return json.load(f)
            except:
                logging.error(f"The user settings file is corrupted: {file}")
                return {}
        else:
            return {}

    def save_settings(self, request, settings):
        """Replace the settings file after a successful write.

        Atomic replacement also requires write access to the target directory.
        """
        file = self.user_manager.get_request_user_filepath(
            request, "comfy.settings.json")
        # Follow existing settings symlinks before replacing the file.
        try:
            file = os.path.realpath(file, strict=True)
            fd = os.open(file, os.O_WRONLY)
        except FileNotFoundError:
            file = os.path.realpath(file)
            previous = None
        else:
            try:
                previous = os.fstat(fd)
            finally:
                os.close(fd)

        # A private staging directory lets open() honor the usual creation mode.
        with tempfile.TemporaryDirectory(dir=os.path.dirname(file)) as staging_dir:
            temp_path = os.path.join(staging_dir, "comfy.settings.json")
            with open(temp_path, "w") as f:
                json.dump(settings, f, indent=4)
                f.flush()
                if previous is not None:
                    if os.name == "posix":
                        staged = os.fstat(f.fileno())
                        if (staged.st_uid, staged.st_gid) != (previous.st_uid, previous.st_gid):
                            os.fchown(f.fileno(), previous.st_uid, previous.st_gid)
                    os.chmod(temp_path, stat.S_IMODE(previous.st_mode))
                os.fsync(f.fileno())
            os.replace(temp_path, file)

    def add_routes(self, routes):
        @routes.get("/settings")
        async def get_settings(request):
            return web.json_response(self.get_settings(request))

        @routes.get("/settings/{id}")
        async def get_setting(request):
            value = None
            settings = self.get_settings(request)
            setting_id = request.match_info.get("id", None)
            if setting_id and setting_id in settings:
                value = settings[setting_id]
            return web.json_response(value)

        @routes.post("/settings")
        async def post_settings(request):
            settings = self.get_settings(request)
            new_settings = await request.json()
            self.save_settings(request, {**settings, **new_settings})
            return web.Response(status=200)

        @routes.post("/settings/{id}")
        async def post_setting(request):
            setting_id = request.match_info.get("id", None)
            if not setting_id:
                return web.Response(status=400)
            settings = self.get_settings(request)
            settings[setting_id] = await request.json()
            self.save_settings(request, settings)
            return web.Response(status=200)
