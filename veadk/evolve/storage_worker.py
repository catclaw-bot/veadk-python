# Copyright (c) 2025 Beijing Volcano Engine Technology Co., Ltd. and/or its affiliates.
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

"""Killable owner for synchronous TOS IO; no credentials or body in error messages."""

import asyncio
import multiprocessing
import time

from .errors import WorkspaceError


def serve(connection):
    from .storage import TosObjectStore

    try:
        while True:
            request = connection.recv()
            if request is None:
                break
            method, location, credentials, args = request
            try:
                store = TosObjectStore(
                    location, credentials_provider=lambda: credentials
                )
                result = (
                    store._put_sync(*args)
                    if method == "put"
                    else store._get_sync(*args)
                )
                connection.send((True, result))
            except BaseException as error:
                connection.send(
                    (
                        False,
                        str(error)
                        if isinstance(error, WorkspaceError)
                        else "ObjectRequestUnconfirmed",
                    )
                )
    except (EOFError, OSError):
        pass
    finally:
        connection.close()


class ObjectWorker:
    def __init__(self, *, target=serve, timeout=30):
        self.target, self.timeout = target, timeout
        self.process = self.connection = None
        self.lock = asyncio.Lock()
        self.closed = False

    def start(self):
        if self.closed:
            raise WorkspaceError("ObjectStoreClosed")
        if self.process is not None and self.process.is_alive():
            return
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe()
        process = context.Process(
            target=self.target, args=(child,), name="evolve-tos-io", daemon=True
        )
        process.start()
        child.close()
        self.process, self.connection = process, parent

    def abort(self):
        process, self.process = self.process, None
        connection, self.connection = self.connection, None
        if process is not None:
            if process.is_alive():
                process.kill()
            process.join(timeout=0)
        if connection is not None:
            connection.close()
        return process

    async def call(self, *request):
        async with self.lock:
            self.start()
            connection = self.connection

            async def exchange():
                await asyncio.to_thread(connection.send, request)
                return await asyncio.to_thread(connection.recv)

            try:
                success, value = await asyncio.wait_for(exchange(), self.timeout)
            except (asyncio.CancelledError, TimeoutError, EOFError, OSError) as error:
                process = self.abort()
                if process is not None:
                    await asyncio.to_thread(process.join, 0.1)
                if isinstance(error, asyncio.CancelledError):
                    raise
                raise WorkspaceError("ObjectRequestUnconfirmed") from None
            if not success:
                raise WorkspaceError(value)
            return value

    async def close(self, *, deadline=None):
        self.closed = True
        process = self.abort()
        if process is not None:
            timeout = max(
                0,
                min(
                    0.1, (deadline - time.monotonic()) if deadline is not None else 0.1
                ),
            )
            await asyncio.to_thread(process.join, timeout)
