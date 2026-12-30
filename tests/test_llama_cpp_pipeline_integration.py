import json
import datetime as dt
from unittest.mock import Mock

from PIL import Image

from src.model_registry import RegistryConfig, build_toolbox
from src.understanding_pipeline import UnderstandingConfig, UnderstandingPipeline


def test_production_registry_toolbox_pipeline_routes_image_to_local_adapter(monkeypatch,tmp_path):
    from src.llama_cpp_backend import _SERVER_POOL
    from src.model_registry import CATALOG, make_vlm
    _SERVER_POOL.clear()
    monkeypatch.setenv('EAIC_GGUF_DIR',str(tmp_path)); monkeypatch.setenv('EAIC_LLAMA_SERVER',str(tmp_path/'llama-server.exe'))
    # This synthetic integration test exercises routing and image encoding. Supply
    # explicit fresh, passing resource telemetry instead of depending on the host.
    monkeypatch.setattr('src.llama_cpp_backend.local_resource_snapshot', lambda: {
        'captured_at_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'host_ram_available_gib': 8.0, 'gpu_available': True,
        'gpu_vram_free_gib': 6.0, 'gpu_vram_total_gib': 8.0,
        'torch_cuda_allocated_gib': 0.0, 'torch_cuda_reserved_gib': 0.0})
    adapter=make_vlm(CATALOG['gguf-qwen2.5-vl-3b']); adapter.server.process=Mock(); adapter.server.process.poll.return_value=None
    server=adapter.server
    seen=[]
    class R:
        status=200
        def __init__(self,obj): self.obj=obj
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def read(self): return json.dumps(self.obj).encode()
    def fake(req,timeout=1):
        if isinstance(req,str) and req.endswith('/health'): return R({'status':'ok'})
        if isinstance(req,str): return R({'data':[{'id':server.alias}]})
        body=json.loads(req.data); seen.append(body)
        return R({'choices':[{'message':{'content':'A photograph of a person standing beside a bicycle.'}}]})
    monkeypatch.setattr('src.llama_cpp_backend.urllib.request.urlopen',fake)
    cfg=RegistryConfig(mode='local',roles={'local':'gguf-qwen2.5-vl-3b'},manage_memory=False)
    tb,report=build_toolbox(cfg)
    assert tb is not None, report.messages
    image=Image.new('RGB',(32,24),'white')
    result=UnderstandingPipeline(tb,UnderstandingConfig(mode='fast',enable_enhancement=False)).run(image)
    assert seen and all(x['model']==server.alias for x in seen)
    assert any('image_url' in str(x['messages']) for x in seen)
    assert result.candidates['original'].caption
    assert tb.generator.model_id=='Qwen/Qwen2.5-VL-3B-Instruct'
    tb.release_all('integration test cleanup')
