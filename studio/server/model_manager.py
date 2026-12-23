"""Studio inventory. Only server-defined destinations can receive downloads."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import threading
import time
import uuid

import requests

import asr
import model_sources

PIXEL = 'hf:Comfy-Org/PixelDiT'
DEMUCS = '955717e8-8726e21a.th'
DEM_HASH = '8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4'


@dataclass(frozen=True)
class Asset:
    name: str
    source: str = ''
    remote: str = ''
    required: bool = True


def catalog(root, data, remote):
    models = data / 'models'
    # Discovery is limited to weights: no readmes, logs, cache or backup files.
    for key, title, folder, remote_dir, default in (
        ('pid', 'PiD', 'diffusion_models/PiD', 'diffusion_models/pid_', 'pid_1.5_flux1_1024_to_4096_4step_int8_convrot.safetensors'),
        ('clip', 'PixelDiT', 'text_encoders/PixelDiT', 'text_encoders/gemma_', 'gemma_2_2b_it_elm_fp8_scaled.safetensors'),
    ):
        base = models / folder
        names = {p.name for p in base.glob('*.safetensors')}
        if key == 'clip':
            names.update(Path(f).name for f in remote.get(PIXEL, {})
                         if re.fullmatch(r'text_encoders/gemma_[a-zA-Z0-9_.-]+\.safetensors', f))
        files = [Asset(n, PIXEL, remote_dir.split('/')[0] + '/' + n, n == default)
                 for n in [default, *sorted(names - {default})]]
        yield key, title, '图像与视频超分' if key == 'pid' else '文本编码器', base, files
    base = models / 'vae/Flux'
    names = ['UltraFlux-v1-vae.safetensors', 'ae.safetensors']
    files = [Asset(names[0], 'hf:Owen777/UltraFlux-v1', 'vae/diffusion_pytorch_model.safetensors'),
             Asset(names[1], 'hf:Comfy-Org/Z-Image-Turbo', 'split_files/vae/ae.safetensors', False)]
    files.extend(Asset(p.name, required=False) for p in sorted(base.glob('*'))
                 if p.name not in names and p.suffix in ('.sft', '.safetensors'))
    yield 'vae', 'Flux', 'UltraFlux 与标准 VAE 分别校验', base, files
    yield 'dlss5', 'DLSS5', 'NVIDIA 运行库 · 本地维护', models / 'dlss5', [
        Asset(n, required=n in ('nvngx_dlssnr.dll', 'nvngx_vsr.dll', 'vsr_host.dll'))
        for n in sorted({'nvngx_dlssnr.dll', 'nvngx_vsr.dll', 'vsr_host.dll'} |
                        {p.name for p in (models / 'dlss5').glob('*.dll')})]
    yield 'studio', 'Studio NR', '原生渲染引擎 · 本地维护', root / 'engines/dlss5', [Asset('studio_nr.dll')]
    yield 'universr', 'UniverSR', '通用与语音超分', models / 'UniverSR', [
        Asset(f'models/huggingface/{sub}/{n}', f'hf:woongzip1/universr-{repo}', n)
        for sub, repo in [('general', 'audio'), ('speech', 'speech')] for n in ('pytorch_model.bin', 'config.yaml')]
    for size in ('large-v3', 'large-v3-turbo', 'small'):
        repo = 'faster-whisper-' + size
        owner = 'dropbox-dash' if size.endswith('turbo') else 'Systran'
        source = f'hf:{owner}/{repo}'
        base = asr.models_dir() / repo
        vocab = 'vocabulary.txt' if (base / 'vocabulary.txt').exists() and not (base / 'vocabulary.json').exists() else 'vocabulary.json'
        desc = '多语种识别 · 请整套维护，禁止单文件替换' if size == 'small' else '多语种识别'
        yield size, 'Whisper ' + size, desc, base, [
            Asset(n, source, n, n != 'preprocessor_config.json')
            for n in ('model.bin', 'config.json', 'tokenizer.json', vocab, 'preprocessor_config.json')]
    files = []
    for key, name in asr.FUNASR_ZH.items():
        names = ['model.pt', 'configuration.json', 'config.yaml']
        if key != 'punc':
            names.append('am.mvn')
        if key != 'vad':
            names.append('tokens.json')
        if key == 'asr':
            names.append('seg_dict')
        files.extend(Asset(f'{name}/{n}', 'ms:iic/' + name, n) for n in names)
    yield 'funasr', 'FunASR', '中文识别、断句与标点', asr.models_dir(), files
    torch_home = Path(os.environ.get('TORCH_HOME') or Path(os.environ.get('XDG_CACHE_HOME') or Path.home()/'.cache')/'torch')
    yield 'demucs', 'Demucs', 'HTDemucs 人声分离', torch_home / 'hub/checkpoints', [Asset(DEMUCS, 'demucs', DEMUCS)]


def stamp(path):
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    return [st.st_size, st.st_mtime_ns, st.st_ino]


def fingerprint(path):
    before = stamp(path)
    size = before[0]
    with path.open('rb') as f:
        result = {'stamp': before, 'sha256': hashlib.file_digest(f, 'sha256').hexdigest()}
    if size <= 16 * 1024**2:
        raw = path.read_bytes()
        for key, b in [('blob', raw), ('lf', raw.replace(b'\r\n', b'\n'))]:
            result[key] = hashlib.sha1(f'blob {len(b)}\0'.encode() + b).hexdigest()
    if before != stamp(path):
        raise ValueError(f'{path.name} 在校验期间发生变化')
    return result


def matches(local, upstream):
    if upstream.get('sha256'):
        return local['sha256'] == upstream['sha256'].lower()
    return bool(upstream.get('blob')) and upstream['blob'] in (local.get('blob'), local.get('lf'))


class Manager:
    def __init__(self, root, data, proxy, busy):
        self.root, self.data, self.proxy, self.busy = root, data, proxy, busy
        self.lock = threading.Lock()
        self.op = dict(active=False, message='', error='')
        self.cache = data / 'model-index.json'
        self.remote, self.local = {}, {}
        if self.cache.is_file():
            try:
                saved = json.loads(self.cache.read_text('utf-8'))
                self.local, self.remote = saved['local'], saved['remote']
            except (json.JSONDecodeError, KeyError, TypeError):
                self.op['error'] = '模型索引不可读，请重新检查更新并校验。'
        self.errors = set()

    def groups(self):
        return list(catalog(self.root, self.data, self.remote))

    def detail(self, base, asset):
        path = base / asset.name
        sig = stamp(path)
        record = self.local.get(str(path), {})
        if not sig or record.get('stamp') != sig:
            record = {}
        ref = self.remote.get(asset.source, {}).get(asset.remote, {})
        digest = record.get('sha256', '')
        version = digest[:12] if digest else ('未校验' if sig else '未安装')
        latest = ref.get('version', '')
        comparable = bool(ref.get('sha256') or ref.get('blob'))
        same = bool(record and comparable and matches(record, ref))
        bundle = asset.source == 'hf:Systran/faster-whisper-small'
        if not sig:
            status = '文件缺失' if asset.required else '可选'
        elif not sig[0]:
            status = '疑似损坏 · 空文件'
        elif same:
            status = '官方匹配'
            version = latest or version
        elif digest and comparable:
            if sig[0] < ref['size'] and path.suffix not in ('.json', '.txt', '.yaml'):
                status = '疑似损坏 · 小于上游文件'
            elif sig[0] == ref['size']:
                status = '指纹不同 · 待确认'
            else:
                status = '其他版本 · 来源未确认'
        elif not asset.source:
            status = '本地指纹' if digest else '仅本地'
        elif not ref and asset.source in self.remote:
            status = '无同名版本'
        else:
            status = '待校验' if ref else '未联网比对'
        if asset.source in self.errors:
            status += ' · 离线缓存' if ref else ' · 查询失败'
        return dict(name=asset.name, path=str(path.resolve()), bytes=sig[0] if sig else 0,
                    present=bool(sig), required=asset.required, version=version,
                    latest=latest, status=status, sha256=digest, remote_bytes=ref.get('size') or 0,
                    download=bool(not bundle and not asset.remote.startswith('diffusion_models/') and ref.get('url')
                                  and comparable and not same and asset.source not in self.errors))

    def manifest(self):
        items = []
        for key, name, desc, base, assets in self.groups():
            files = [self.detail(base, a) for a in assets]
            items.append(dict(id=key, name=name, desc=desc, dir=str(base), details=files,
                              files=sum(f['present'] for f in files), bytes=sum(f['bytes'] for f in files),
                              ready=all(f['bytes'] and not f['status'].startswith('疑似损坏')
                                        for f in files if f['required'])))
        return dict(root=str(self.data / 'models'), checked_at=time.time(), models=items, operation=self.op)

    def start(self, action, key='', name=''):
        if action not in ('check', 'verify', 'download') or not isinstance(key, str) or not isinstance(name, str):
            raise ValueError('无效操作')
        with self.lock:
            if self.op['active']:
                raise RuntimeError('已有模型任务运行中')
            targets = [(base, a) for k, _, _, base, assets in self.groups() if not key or key == k
                       for a in assets if not name or name == a.name]
            if not targets:
                raise ValueError('未登记的模型或文件')
            if action == 'download':
                if not key or not name or len(targets) != 1 or not self.detail(*targets[0])['download']:
                    raise ValueError('请先检查更新并选择可下载的文件')
                if self.busy():
                    raise RuntimeError('请等待推理或其他模型下载完成')
            self.op = dict(active=True, message='正在准备…', error='', action=action)
            threading.Thread(target=self.run, args=(action, targets), daemon=True).start()
            return self.op

    def run(self, action, targets):
        message, errors = '', []
        try:
            if action == 'check':
                sources = {a.source for _, a in targets if a.source}
                with ThreadPoolExecutor(max_workers=4) as pool:
                    tasks = {pool.submit(model_sources.fetch, s, self.proxy): s for s in sources}
                    for i, task in enumerate(as_completed(tasks), 1):
                        source = tasks[task]
                        self.op['message'] = f'检查上游 {i}/{len(tasks)} · {source}'
                        if task.exception():
                            self.errors.add(source)
                            errors.append(f'{source}：{type(task.exception()).__name__}')
                            continue
                        refs = task.result()
                        if source == 'demucs':
                            refs[DEMUCS]['sha256'] = DEM_HASH
                        self.remote[source] = refs
                        self.errors.discard(source)
                message = f'已检查 {len(sources)-len(errors)}/{len(sources)} 个来源。执行完整性校验可比对本地文件。'
            elif action == 'verify':
                paths = [base / a.name for base, a in targets if (base / a.name).is_file()]
                for i, path in enumerate(paths, 1):
                    self.op['message'] = f'校验 {i}/{len(paths)} · {path.name}'
                    self.local[str(path)] = fingerprint(path)
                rows = [self.detail(base, a) for base, a in targets]
                counts = [f"{label} {sum(r['status'].startswith(label) for r in rows)}"
                          for label in ('官方匹配', '其他版本', '指纹不同', '疑似损坏', '文件缺失')]
                message = f'已计算 {len(paths)} 个文件指纹 · ' + ' · '.join(counts)
            else:
                message = self.install(*targets[0])
            self.data.mkdir(parents=True, exist_ok=True)
            tmp = self.cache.with_suffix('.tmp')
            tmp.write_text(json.dumps(dict(remote=self.remote, local=self.local)), 'utf-8')
            tmp.replace(self.cache)
        except (OSError, ValueError, RuntimeError, KeyError, requests.RequestException) as exc:
            errors.append(str(exc)[:220])
        finally:
            self.op = dict(active=False, message=message, error='；'.join(errors))

    def install(self, base, asset):
        # Re-fetch authoritative metadata: never use a download URL from disk or the client.
        ref = model_sources.fetch(asset.source, self.proxy)[asset.remote]
        if asset.source == 'demucs':
            ref['sha256'] = DEM_HASH
        old = self.remote[asset.source][asset.remote]
        if any(ref.get(k) != old.get(k) for k in ('sha256', 'blob', 'size')):
            raise ValueError('上游版本已变，请重新检查更新')
        dest = base / asset.name
        original = stamp(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.is_symlink() or not dest.resolve().is_relative_to(base.resolve()):
            raise ValueError('目标指向模型目录外，已停止')
        size = ref.get('size') or 0
        if shutil.disk_usage(dest.parent).free < size + (original[0] if original else 0):
            raise ValueError('下载和备份所需空间不足')
        proxy = {'https': self.proxy} if self.proxy else None
        tmp = dest.with_name(uuid.uuid4().hex + '.part')
        try:
            with requests.get(ref['url'], proxies=proxy, timeout=(12, 60), stream=True) as response:
                response.raise_for_status()
                with tmp.open('xb') as f:
                    for block in response.iter_content(1024**2):
                        f.write(block)
                        if size and f.tell() > size:
                            raise ValueError('下载长度超出上游记录')
                        self.op['message'] = f'下载 {dest.name} · {f.tell()/1048576:.1f} MB'
            self.op['message'] = '正在核对下载文件…'
            record = fingerprint(tmp)
            if (size and tmp.stat().st_size != size) or not matches(record, ref):
                raise ValueError('下载文件校验失败，原文件未改动')
            if stamp(dest) != original or self.busy():
                raise ValueError('目标文件已变化或引擎忙，请稍后重试')
            backup = None
            if original:
                backup = dest.with_name(dest.name + '.' + uuid.uuid4().hex[:10] + '.bak')
                shutil.copy2(dest, backup)
            tmp.replace(dest)
            record['stamp'] = stamp(dest)
            self.local[str(dest)] = record
            return '已校验并安装，重启客户端后生效。' + (f'备份：{backup}' if backup else '')
        finally:
            tmp.unlink(missing_ok=True)
