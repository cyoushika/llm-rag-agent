from __future__ import annotations
from pathlib import Path
from typing import Dict, Any
from jinja2 import Environment, FileSystemLoader, StrictUndefined

class PromptRenderer:
    def __init__(self,templates_dir:str = "src/prompt/templates")->None:
        self.env = Environment(
            loader = FileSystemLoader(templates_dir),
            autoescape = False,
            undefined = StrictUndefined,
            trim_blocks = True,
            lstrip_blocks = True,
        )
    
    def render(self, template_name:str, **kwargs: Dict[str,Any])->str:
        tpl = self.env.get_template(template_name)
        return tpl.render(**kwargs)