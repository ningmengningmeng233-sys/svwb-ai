"""SVWB 本地中文对战试炼台（零外部 Web 框架依赖，stdlib ThreadingHTTPServer）。"""

from svwb_ai.web.server import WorkbenchState, create_workbench_server

__all__ = ["WorkbenchState", "create_workbench_server"]
