import os
from roboflow import Roboflow

rf = Roboflow(api_key=os.environ.get("ROBOFLOW_API_KEY", ""))
project = rf.workspace("rohans-workspace-2ejlc").project("electricity_meter-zpbh9")
version = project.version(2)
dataset = version.download("yolo26")
