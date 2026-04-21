import os
import re
import time
import uuid
import json
import requests as http_req
import urllib3
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from flask import Flask, render_template, request, jsonify, Response, stream_with_context
import yt_dlp
from openai import OpenAI

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

app = Flask(__name__)

UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {'mp4', 'mov', 'avi', 'mkv', 'webm', 'm4v', '3gp'}

openai_client = OpenAI(
    base_url=os.environ.get('AI_INTEGRATIONS_OPENAI_BASE_URL'),
    api_key=os.environ.get('AI_INTEGRATIONS_OPENAI_API_KEY', 'dummy'),
)

BROWSER_HEADERS = {
    'User-Agent': (
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
        'AppleWebKit/537.36 (KHTML, like Gecko) '
        'Chrome/124.0.0.0 Safari/537.36'
    ),
    'Referer': 'https://www.tiktok.com/',
    'Origin': 'https://www.tiktok.com',
    'Accept-Language': 'en-US,en;q=0.9,ar;q=0.8',
    'Accept': '*/*',
    'Connection': 'keep-alive',
}

BASE_YDL_OPTS = {
    'quiet': True,
    'no_warnings': True,
    'format': 'best',
    'nocheckcertificate': True,
    'http_headers': BROWSER_HEADERS,
}


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def keywords_from_filename(filename):
    """Turn a filename into a clean keyword string for searching."""
    name = os.path.splitext(filename)[0]
    name = name.replace('_', ' ').replace('-', ' ').replace('.', ' ')
    name = re.sub(r'[^\w\s\u0600-\u06FF]', ' ', name)
    return ' '.join(name.split())[:80]


def extract_hashtags_from_text(text):
    return re.findall(r'#[\w\u0600-\u06FF]+', text)


def _do_ddg_search(keywords):
    """Run two DuckDuckGo searches — English + Arabic — and return combined results."""
    from duckduckgo_search import DDGS
    results = []
    with DDGS() as ddgs:
        for r in ddgs.text(
            f'tiktok viral trending hashtags "{keywords}" 2026',
            max_results=5
        ):
            results.append(r)
        for r in ddgs.text(
            f'تيك توك تريند هاشتاقات شائعة {keywords} 2026',
            max_results=4
        ):
            results.append(r)
    return results


def search_tiktok_trends(keywords, timeout=12):
    """
    Search for current TikTok trends for the given keywords.
    Returns (results, hashtags_found, timed_out).
    """
    if not keywords or len(keywords.strip()) < 2:
        return [], [], False

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(_do_ddg_search, keywords)
        try:
            results = future.result(timeout=timeout)
        except FutureTimeout:
            return [], [], True
        except Exception:
            return [], [], False

    # Extract any hashtags mentioned in snippets/titles
    combined_text = ' '.join(
        (r.get('title', '') + ' ' + r.get('body', ''))
        for r in results
    )
    found_hashtags = list(dict.fromkeys(extract_hashtags_from_text(combined_text)))
    return results, found_hashtags, False


def get_video_metadata(filepath):
    size_bytes = os.path.getsize(filepath)
    duration = None
    try:
        from moviepy.editor import VideoFileClip
        clip = VideoFileClip(filepath)
        duration = clip.duration
        clip.reader.close()
        if clip.audio:
            clip.audio.reader.close_proc()
    except Exception:
        pass
    return {'size_bytes': size_bytes, 'duration': duration}


def generate_ai_suggestions(filename, duration, size_bytes, trend_results, trend_hashtags):
    """Generate Arabic hashtags and caption, enriched with real trend search data."""
    size_mb = round(size_bytes / (1024 * 1024), 2)
    dur_str = f"{int(duration // 60)}:{int(duration % 60):02d}" if duration else 'غير معروف'

    trend_section = ''
    if trend_results:
        snippets = []
        for r in trend_results[:5]:
            title = r.get('title', '').strip()
            body = (r.get('body', '') or '').strip()[:120]
            if title:
                snippets.append(f'- {title}: {body}')
        if snippets:
            trend_section = (
                '\n\nنتائج البحث الفعلية عن التريند الحالي في تيك توك:\n'
                + '\n'.join(snippets)
            )
        if trend_hashtags:
            trend_section += (
                '\n\nهاشتاقات وجدتها في نتائج البحث: '
                + ' '.join(trend_hashtags[:15])
            )

    prompt = f"""أنت خبير في التسويق الرقمي على تيك توك في عام 2026.
لديك فيديو بالمعلومات التالية:
- اسم الملف: {filename}
- المدة: {dur_str}
- الحجم: {size_mb} ميغابايت
{trend_section}

المطلوب:
1. بناءً على المعلومات أعلاه ونتائج البحث الفعلية، اقترح 12 هاشتاقاً قوياً وشائعاً مناسباً لنشر هذا الفيديو على تيك توك (خليط من العربية والإنجليزية).
2. اكتب كابشن جذاباً باللغة العربية مناسباً لتيك توك (جملتان إلى ثلاث جمل، مع إيموجي).

استخدم الهاشتاقات الواردة في نتائج البحث إذا كانت مناسبة، وأضف هاشتاقات شائعة مكملة.

أجب بصيغة JSON فقط بدون أي نص إضافي:
{{
  "hashtags": ["#هاشتاق1", "#هاشتاق2", ...],
  "caption": "نص الكابشن"
}}"""

    response = openai_client.chat.completions.create(
        model='gpt-5-mini',
        max_completion_tokens=600,
        messages=[{'role': 'user', 'content': prompt}],
    )
    raw = (response.choices[0].message.content or '').strip()

    # Strip markdown fences if present
    if '```' in raw:
        parts = raw.split('```')
        raw = parts[1] if len(parts) > 1 else raw
        if raw.startswith('json'):
            raw = raw[4:]
    raw = raw.strip()

    # Try direct parse
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        pass

    # Try to find a JSON object anywhere in the text
    m = re.search(r'\{[^{}]*"hashtags"[^{}]*\}', raw, re.DOTALL)
    if m:
        try:
            return json.loads(m.group())
        except Exception:
            pass

    # Fallback: extract any hashtags from the raw text and return defaults
    found = re.findall(r'#[\w\u0600-\u06FF]+', raw)
    return {
        'hashtags': found[:12] if found else ['#مصر', '#تريند', '#fyp', '#explore', '#viral'],
        'caption': 'لم يتمكن الذكاء الاصطناعي من توليد الكابشن — حاول مرة أخرى.',
    }


# ─────────────────────────────────────────────
# Egypt Trends
# ─────────────────────────────────────────────

EGYPT_BASE_HASHTAGS = [
    '#مصر', '#تيك_توك_مصر', '#القاهرة', '#مصريين',
    '#الاسكندرية', '#fyp', '#viral', '#CapCut',
    '#اكسبلور', '#تيك_توك',
]

EGYPT_CACHE_TTL = 3600   # 1 hour in seconds

_egypt_cache = {
    'videos': None,
    'hashtags': None,
    'fetched_at': None,   # Unix timestamp of last successful fetch
}


def _cache_age_seconds():
    """Seconds since the last successful Egypt trends fetch, or None if never fetched."""
    if _egypt_cache['fetched_at'] is None:
        return None
    return int(time.time() - _egypt_cache['fetched_at'])


def _cache_age_label(age_secs):
    """Return a human-readable Arabic age string."""
    if age_secs is None:
        return None
    if age_secs < 60:
        return 'منذ أقل من دقيقة'
    if age_secs < 3600:
        mins = age_secs // 60
        return f'منذ {mins} دقيقة' if mins == 1 else f'منذ {mins} دقائق'
    hours = age_secs // 3600
    return f'منذ {hours} ساعة' if hours == 1 else f'منذ {hours} ساعات'


def _cache_is_fresh():
    age = _cache_age_seconds()
    return age is not None and age < EGYPT_CACHE_TTL


def _parse_ddg_images(images):
    """DuckDuckGo returns images as a string repr of a dict — parse it safely."""
    if isinstance(images, dict):
        return images
    if isinstance(images, str) and images.strip().startswith('{'):
        try:
            import ast
            return ast.literal_eval(images)
        except Exception:
            pass
    return {}


def _tiktok_username(url):
    m = re.search(r'tiktok\.com/@([^/?#]+)', url)
    return '@' + m.group(1) if m else ''


def _do_egypt_trends_search():
    """
    Search DuckDuckGo for Egyptian TikTok content.
    Uses two targeted queries, filters to TikTok-only, handles rate-limits gracefully.
    """
    from duckduckgo_search import DDGS

    videos_raw = []
    text_results = []

    with DDGS() as ddgs:
        # ── Primary video query (Arabic → best TikTok hit rate) ──
        try:
            for r in ddgs.videos('tiktok مصر تريند 2026', max_results=15):
                if 'tiktok.com' in (r.get('content') or ''):
                    videos_raw.append(r)
        except Exception:
            pass

        # ── Secondary query if we still need more cards ──
        if len(videos_raw) < 8:
            try:
                seen = {r.get('content') for r in videos_raw}
                for r in ddgs.videos('tiktok egypt arabic viral 2026', max_results=12):
                    url = r.get('content') or ''
                    if 'tiktok.com' in url and url not in seen:
                        videos_raw.append(r)
                        seen.add(url)
            except Exception:
                pass

        # ── Hashtag text search (single query to avoid rate-limit) ──
        try:
            for r in ddgs.text(
                'أكثر الهاشتاقات شيوعاً تيك توك مصر 2026',
                max_results=8
            ):
                text_results.append(r)
        except Exception:
            pass

    return videos_raw[:12], text_results


def get_egypt_trends(timeout=25):
    """
    Fetch trending Egyptian TikTok content via DuckDuckGo.
    Returns (videos, hashtags, timed_out).
    """
    from collections import Counter

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(_do_egypt_trends_search)
        try:
            videos_raw, text_results = future.result(timeout=timeout)
        except FutureTimeout:
            return [], EGYPT_BASE_HASHTAGS[:5], True
        except Exception:
            return [], EGYPT_BASE_HASHTAGS[:5], False

    # ── Build video cards (TikTok-only, real thumbnails) ──
    seen_urls = set()
    videos = []
    for r in videos_raw:
        url = r.get('content') or ''
        if not url or url in seen_urls:
            continue
        seen_urls.add(url)

        images = _parse_ddg_images(r.get('images') or {})
        thumbnail = (
            images.get('large') or images.get('medium') or
            images.get('small') or ''
        )
        username = _tiktok_username(url)
        stats = r.get('statistics') or {}
        if isinstance(stats, str):
            try:
                import ast
                stats = ast.literal_eval(stats)
            except Exception:
                stats = {}
        view_count = stats.get('viewCount') or 0

        videos.append({
            'title': (r.get('title', '') or username or 'فيديو تيك توك')[:90],
            'thumbnail': thumbnail,
            'url': url,
            'username': username,
            'duration': r.get('duration', '') or '',
            'published': (r.get('published', '') or '')[:10],
            'views': int(view_count) if str(view_count).isdigit() else 0,
        })
        if len(videos) >= 10:
            break

    # ── Extract hashtags ──
    all_text = ' '.join(
        (r.get('title', '') + ' ' + r.get('body', ''))
        for r in text_results
    )
    all_text += ' ' + ' '.join(v.get('title', '') for v in videos)
    found_tags = re.findall(r'#[\w\u0600-\u06FF]+', all_text)
    tag_counts = Counter(t.lower() for t in found_tags)

    extra = [
        t for t, _ in tag_counts.most_common(10)
        if t not in {b.lower() for b in EGYPT_BASE_HASHTAGS}
    ]
    final = list(dict.fromkeys(EGYPT_BASE_HASHTAGS + extra))[:10]

    return videos, final, False


def extract_best_format(info):
    formats = info.get('formats', [])
    wm_free = [
        f for f in formats
        if 'no_watermark' in f.get('format_id', '').lower()
        or f.get('format_note', '').lower() == 'download'
        or 'download' in f.get('format_id', '').lower()
    ]
    if wm_free:
        candidate = max(wm_free, key=lambda f: (f.get('height') or 0, f.get('filesize') or 0))
    elif formats:
        mp4s = [f for f in formats if f.get('ext') == 'mp4' and f.get('url')]
        pool = mp4s or formats
        candidate = max(pool, key=lambda f: (f.get('height') or 0, f.get('filesize') or 0))
    else:
        return info.get('url', ''), {}

    cdn_url = candidate.get('url', '') or info.get('url', '')
    format_headers = dict(candidate.get('http_headers', {}))
    merged = {**BROWSER_HEADERS, **format_headers}
    return cdn_url, merged


# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/analyze_video', methods=['POST'])
def analyze_video():
    url = request.json.get('url')
    if not url:
        return jsonify({'success': False, 'error': 'الرجاء وضع رابط الفيديو'})

    try:
        with yt_dlp.YoutubeDL(BASE_YDL_OPTS) as ydl:
            info = ydl.extract_info(url, download=False)
            tags = info.get('tags', [])
            description = info.get('description', '')
            if not tags:
                tags = [tag.strip('#') for tag in description.split() if tag.startswith('#')]

            return jsonify({
                'success': True,
                'title': info.get('title', 'فيديو تيك توك'),
                'description': description,
                'author': info.get('uploader', 'غير معروف'),
                'views': info.get('view_count', 0),
                'likes': info.get('like_count', 0),
                'comment_count': info.get('comment_count', 0),
                'tags': tags,
                'thumbnail': info.get('thumbnail', ''),
                'duration': info.get('duration'),
                'original_url': url,
            })
    except Exception as e:
        return jsonify({'success': False, 'error': 'خطأ في جلب البيانات: ' + str(e)})


@app.route('/proxy_download')
def proxy_download():
    tiktok_url = request.args.get('url', '').strip()
    if not tiktok_url:
        return 'Missing url parameter', 400

    try:
        with yt_dlp.YoutubeDL(BASE_YDL_OPTS) as ydl:
            info = ydl.extract_info(tiktok_url, download=False)

        cdn_url, req_headers = extract_best_format(info)
        if not cdn_url:
            return 'Could not resolve download URL', 502

        raw_title = info.get('title', 'tiktok_video')
        safe_title = ''.join(c for c in raw_title if c.isalnum() or c in (' ', '-', '_'))[:60].strip()
        filename = f"{safe_title or 'tiktok_video'}.mp4"

        upstream = http_req.get(cdn_url, headers=req_headers, stream=True, verify=False, timeout=30)
        if upstream.status_code not in (200, 206):
            return f'Upstream returned {upstream.status_code}', 502

        content_length = upstream.headers.get('Content-Length')

        def generate():
            for chunk in upstream.iter_content(chunk_size=65536):
                if chunk:
                    yield chunk

        resp_headers = {
            'Content-Disposition': f'attachment; filename="{filename}"',
            'Content-Type': 'video/mp4',
            'Cache-Control': 'no-cache',
            'X-Accel-Buffering': 'no',
        }
        if content_length:
            resp_headers['Content-Length'] = content_length

        return Response(stream_with_context(generate()), status=200, headers=resp_headers)
    except Exception as e:
        return f'خطأ: {str(e)}', 500


@app.route('/upload_video', methods=['POST'])
def upload_video():
    if 'video' not in request.files:
        return jsonify({'success': False, 'error': 'لم يتم اختيار أي ملف.'})

    file = request.files['video']
    if file.filename == '':
        return jsonify({'success': False, 'error': 'اسم الملف فارغ.'})

    if not allowed_file(file.filename):
        return jsonify({'success': False, 'error': 'صيغة الملف غير مدعومة. يُرجى رفع ملف فيديو (MP4، MOV، AVI، إلخ).'})

    ext = file.filename.rsplit('.', 1)[1].lower()
    unique_name = f"{uuid.uuid4().hex}.{ext}"
    filepath = os.path.join(UPLOAD_FOLDER, unique_name)

    try:
        file.save(filepath)
        meta = get_video_metadata(filepath)
        size_bytes = meta['size_bytes']
        duration = meta['duration']

        size_mb = round(size_bytes / (1024 * 1024), 2)
        dur_str = None
        if duration:
            m, s = int(duration // 60), int(duration % 60)
            dur_str = f"{m}:{s:02d}"

        # ── Real-world trend search ──
        keywords = keywords_from_filename(file.filename)
        trend_results, trend_hashtags, timed_out = search_tiktok_trends(keywords, timeout=12)
        trend_search_used = bool(trend_results) and not timed_out

        # Build display snippets (title + trimmed body, max 4)
        display_snippets = []
        for r in trend_results[:4]:
            title = (r.get('title', '') or '').strip()
            body = (r.get('body', '') or '').strip()[:100]
            url_src = (r.get('href', '') or r.get('url', '') or '').strip()
            if title:
                display_snippets.append({'title': title, 'body': body, 'url': url_src})

        # ── AI suggestions enriched with real data ──
        try:
            suggestions = generate_ai_suggestions(
                file.filename, duration, size_bytes,
                trend_results, trend_hashtags
            )
            hashtags = suggestions.get('hashtags', [])
            caption = suggestions.get('caption', '')
        except Exception as ai_err:
            hashtags = trend_hashtags[:10] if trend_hashtags else []
            caption = f'تعذّر توليد الاقتراحات: {str(ai_err)}'

        return jsonify({
            'success': True,
            'filename': file.filename,
            'size_mb': size_mb,
            'duration': dur_str,
            'hashtags': hashtags,
            'caption': caption,
            'trend_search_used': trend_search_used,
            'trend_timed_out': timed_out,
            'trend_snippets': display_snippets,
            'trend_keywords_found': trend_hashtags[:8],
        })
    except Exception as e:
        return jsonify({'success': False, 'error': 'حدث خطأ أثناء معالجة الملف: ' + str(e)})
    finally:
        try:
            if os.path.exists(filepath):
                os.remove(filepath)
        except Exception:
            pass


@app.route('/egypt_trends')
def egypt_trends_route():
    force_refresh = request.args.get('refresh') == '1'

    # ── Serve from cache if fresh and not forced ──
    if not force_refresh and _cache_is_fresh():
        age = _cache_age_seconds()
        return jsonify({
            'success': True,
            'videos': _egypt_cache['videos'],
            'hashtags': _egypt_cache['hashtags'],
            'count': len(_egypt_cache['videos']),
            'timed_out': False,
            'from_cache': True,
            'cache_age_seconds': age,
            'cache_age_label': _cache_age_label(age),
        })

    # ── Fetch fresh data ──
    videos, hashtags, timed_out = get_egypt_trends(timeout=22)

    # Only store in cache when the fetch actually succeeded
    if not timed_out and videos:
        _egypt_cache['videos'] = videos
        _egypt_cache['hashtags'] = hashtags
        _egypt_cache['fetched_at'] = time.time()

    age = _cache_age_seconds()
    return jsonify({
        'success': True,
        'videos': videos,
        'hashtags': hashtags,
        'count': len(videos),
        'timed_out': timed_out,
        'from_cache': False,
        'cache_age_seconds': 0 if (not timed_out and videos) else age,
        'cache_age_label': 'الآن' if (not timed_out and videos) else _cache_age_label(age),
    })


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
