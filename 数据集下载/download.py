from roboflow import Roboflow
rf = Roboflow(api_key="KwWKgkwJGbdRbhoEiukl")
project = rf.workspace("tokir").project("warship-hi2by")
version = project.version(2)
dataset = version.download("folder")