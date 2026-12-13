"""Regression tests for Windows sharing violations. No GP training is needed."""
import ast
import errno
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import time
import traceback
import types
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]


def load_store():
    # Isolate file-I/O tests from unrelated model dependencies.
    package=types.ModuleType('_workbench_io_test');package.__path__=[]
    engine=types.ModuleType('_workbench_io_test.engine');engine.validate_project=lambda p:None
    modules={'_workbench_io_test':package,'_workbench_io_test.engine':engine}
    with patch.dict(sys.modules,modules):
        spec=importlib.util.spec_from_file_location('_workbench_io_test.store',ROOT/'workbench/store.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def sharing_error(code=5):
    exc=PermissionError(errno.EACCES,'Simulated Windows file contention')
    exc.winerror=code
    return exc


class WindowsIOTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.store=load_store();self.path=self.root/'status.json'
        self.store.atomic_json(self.path,{'revision':0,'label':'旧状态'})
    def tearDown(self):self.temp.cleanup()

    def test_transient_access_errors_retry_without_removing_old_json(self):
        original=self.store.os.replace;count=0
        def busy_then_free(src,dst):
            nonlocal count
            count+=1
            if count<=3:
                self.assertEqual(json.loads(self.path.read_text(encoding='utf-8'))['revision'],0)
                raise sharing_error([5,32,33][count-1])
            return original(src,dst)
        with patch.object(self.store.os,'replace',side_effect=busy_then_free),patch.object(self.store.time,'sleep') as sleep:
            self.store.atomic_json(self.path,{'revision':1,'label':'新状态'})
        self.assertEqual(count,4);self.assertEqual(sleep.call_count,3)
        self.assertEqual(self.store.read_json(self.path)['label'],'新状态')
        self.assertEqual(list(self.root.glob('*.tmp')),[])

    def test_permanent_access_error_is_bounded_and_preserves_destination(self):
        with patch.object(self.store.os,'replace',side_effect=sharing_error()),patch.object(self.store.time,'sleep') as sleep:
            with self.assertRaises(PermissionError):self.store.atomic_json(self.path,{'revision':1})
        self.assertEqual(sleep.call_count,19)
        self.assertLess(sum(c.args[0] for c in sleep.call_args_list),2)
        self.assertEqual(self.store.read_json(self.path)['revision'],0)
        self.assertEqual(list(self.root.glob('*.tmp')),[])

    def test_disk_error_is_not_retried_or_swallowed(self):
        with patch.object(self.store.os,'replace',side_effect=OSError(errno.ENOSPC,'disk full')),patch.object(self.store.time,'sleep') as sleep:
            with self.assertRaises(OSError):self.store.atomic_json(self.path,{'revision':1})
        sleep.assert_not_called();self.assertEqual(self.store.read_json(self.path)['revision'],0)

    def test_invalid_json_does_not_replace_previous_valid_state(self):
        with self.assertRaises(ValueError):self.store.atomic_json(self.path,{'value':float('nan')})
        self.assertEqual(self.store.read_json(self.path)['revision'],0)

    def test_read_retries_sharing_error_but_not_corrupt_json(self):
        with patch.object(Path,'read_text',side_effect=[sharing_error(32),'{"revision": 2}']),patch.object(self.store.time,'sleep'):
            self.assertEqual(self.store.read_json(self.path)['revision'],2)
        with patch.object(Path,'read_text',return_value='{broken'),patch.object(self.store.time,'sleep') as sleep:
            with self.assertRaises(json.JSONDecodeError):self.store.read_json(self.path)
        sleep.assert_not_called()

    def worker_main(self,events,atomic):
        # Execute the actual worker main function with a minimal event source.
        tree=ast.parse((ROOT/'workbench/worker.py').read_text(encoding='utf-8'))
        main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
        req={'specs':[{'name':'model','id':'test'}],'seeds':[1],'config':{'budget':3},
             'dataset':{'name':'fixture'},'noise_sd':0.,'drift_sd':0.}
        fake_torch=types.SimpleNamespace(set_num_threads=lambda n:None,manual_seed=lambda n:None,__version__='test')
        env={'Path':Path,'read_json':lambda p:req if p.name=='request.json' else {},'atomic_json':atomic,
             'torch':fake_torch,'hashlib':hashlib,'ROOT':ROOT,'time':time,'json':json,
             'traceback':traceback,'benchmark_events':events,'np':types.SimpleNamespace(mean=lambda x:sum(x)/len(x))}
        exec(compile(ast.Module(body=[main],type_ignores=[]),'<actual worker.main>','exec'),env)
        return env['main']

    def test_worker_does_not_count_storage_failure_as_model_failure(self):
        writes=[];calls=0
        def atomic(p,d):
            nonlocal calls
            writes.append((p.name,d))
            if p.name=='status.json':
                calls+=1
                if calls==2:raise sharing_error()
        events=lambda *a,**k:iter([{'kind':'propose','round':0,'ids':['a']}])
        with self.assertRaises(PermissionError):self.worker_main(events,atomic)(self.root)
        self.assertFalse(any(name.startswith('run_') for name,d in writes))

    def test_worker_still_reports_actual_model_errors(self):
        writes=[]
        def broken(*a,**k):raise ValueError('model fitting failed')
        self.worker_main(broken,lambda p,d:writes.append((p.name,d)))(self.root)
        runs=[d for name,d in writes if name.startswith('run_')]
        self.assertEqual(len(runs),1);self.assertEqual(runs[0]['status'],'failed')
        self.assertEqual(writes[-1][1]['state'],'completed_with_failures')
        self.assertEqual(writes[-1][1]['failures'],1)

if __name__=='__main__':unittest.main()
