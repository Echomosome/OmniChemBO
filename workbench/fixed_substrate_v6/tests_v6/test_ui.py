from streamlit.testing.v1 import AppTest
from workbench import store

def test_workbench_pages_and_condition_details(tmp_path,monkeypatch):
    monkeypatch.setattr(store,'HOME',tmp_path)
    at=AppTest.from_file('workbench_app.py',default_timeout=60).run()
    assert not at.exception and not at.error
    at.button(key='weekly_replaynext').click().run()
    assert not at.error
    frames=[x.value for x in at.dataframe]
    assert any('溶剂（SMILES）' in f.columns and len(f)==10 for f in frames)
    at.button(key='weekly_replaynext').click().run()
    assert not at.error
    assert any('实测产率 / %' in f.value.columns and len(f.value)==10 for f in at.dataframe)
    for page in ['结果比较','运行 benchmark','真实实验','自定义数据 benchmark','模型管理']:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception and not at.error, [(e.value) for e in at.error]
    at.sidebar.radio[0].set_value('真实实验').run()
    at.selectbox(key='realmodel').set_value('onehot_random').run()
    next(b for b in at.button if b.label=='创建并保存项目').click().run()
    assert not at.error and len(store.projects())==1
    next(b for b in at.button if b.label=='生成并确认下一批').click().run()
    assert not at.error
    pid=store.projects()[0][0];p=store.read_json(store.project_path(pid));assert len(p['pending'])==10
    assert any('溶剂（SMILES）' in f.value.columns and len(f.value)==10 for f in at.dataframe)
