import asyncio

import pytest
from test_sql import Image, Page, User, db, reset_tables, sa

assert db  # fix flake8


@pytest.mark.benchmark(group="sql-crud")
def test_benchmark_model_create(db, benchmark):
    loop = asyncio.get_event_loop()
    loop.run_until_complete(reset_tables(Image))

    async def action():
        await Image.objects.create(
            name="Image",
            path="/media/some/path/",
            alpha=255,
            data=b"12345678",
            metadata={"tag": "sunset"},
        )

    def run():
        loop.run_until_complete(action())

    benchmark(run)


@pytest.mark.benchmark(group="sql-crud")
def test_benchmark_model_update(db, benchmark):
    loop = asyncio.get_event_loop()
    loop.run_until_complete(reset_tables(User, Page))

    author = User(name="test")
    loop.run_until_complete(author.save())
    page = Page(title="Hello", author=author)
    loop.run_until_complete(page.save())

    i = 0

    async def update():
        nonlocal i
        i += 1
        page.visits += 1
        await page.save()

    def run():
        loop.run_until_complete(update())

    benchmark(run)


def prepare_benchmark(n: int):
    loop = asyncio.get_event_loop()
    loop.run_until_complete(reset_tables(Image))
    images = []

    async def make():
        images.append(
            await Image.objects.create(
                name=f"Image {i}",
                path=f"/media/some/path/{i}",
                alpha=i % 255,
                # size=(320, 240),
                data=b"12345678",
                metadata={"tag": "sunset"},
            )
        )

    for i in range(n):
        loop.run_until_complete(make())

    return images


@pytest.mark.benchmark(group="sql-get")
def test_benchmark_get(db, benchmark):
    """Do a normal get query where the item is not in the cache"""
    loop = asyncio.get_event_loop()
    prepare_benchmark(n=1)
    Image.objects.cache.clear()

    async def task():
        image = await Image.objects.get(name="Image 0")
        assert image.name == "Image 0"

    benchmark(lambda: loop.run_until_complete(task()))


@pytest.mark.benchmark(group="sql-get")
def test_benchmark_get_cached(db, benchmark):
    """Do a normal get query where the item is in the cache"""
    loop = asyncio.get_event_loop()
    images = prepare_benchmark(n=1)
    assert images

    async def task():
        image = await Image.objects.get(name="Image 0")
        assert image.name == "Image 0"

    benchmark(lambda: loop.run_until_complete(task()))


@pytest.mark.benchmark(group="sql-get")
def test_benchmark_get_raw(db, benchmark):
    """Do a prebuilt get query with restoring without cache"""
    loop = asyncio.get_event_loop()
    prepare_benchmark(n=1)
    q = Image.objects.filter(name="Image 0").query("select")
    Image.objects.cache.clear()

    async def task():
        async with Image.objects.connection() as conn:
            cursor = await conn.execute(q)
            row = cursor.fetchone()
            image = await Image.restore(row)
            assert image.name == "Image 0"

    benchmark(lambda: loop.run_until_complete(task()))


@pytest.mark.benchmark(group="sql-get")
def test_benchmark_get_raw_str(db, benchmark):
    """Do a prebuilt get query with restoring without cache"""
    loop = asyncio.get_event_loop()
    images = prepare_benchmark(n=1)
    assert images
    query = Image.objects.filter(name="Image 0").query("select")
    q = sa.text(str(query.compile(db, compile_kwargs={"literal_binds": True})))

    async def task():
        async with Image.objects.connection() as conn:
            cursor = await conn.execute(q, {"name_1": "Image 0"})
            row = cursor.fetchone()
            image = await Image.restore(row)
            assert image.name == "Image 0"

    benchmark(lambda: loop.run_until_complete(task()))


@pytest.mark.benchmark(group="sql-get")
def test_benchmark_get_raw_cached(db, benchmark):
    """Do a prebuilt get query with restoring with cache"""
    loop = asyncio.get_event_loop()
    images = prepare_benchmark(n=1)
    assert images
    q = Image.objects.filter(name="Image 0").query("select")
    # Image.objects.cache.clear()

    async def task():
        async with Image.objects.connection() as conn:
            cursor = await conn.execute(q)
            row = cursor.fetchone()
            image = await Image.restore(row)
            assert image.name == "Image 0"

    benchmark(lambda: loop.run_until_complete(task()))


@pytest.mark.benchmark(group="sql-get")
def test_benchmark_get_raw_row(db, benchmark):
    """Do a prebuilt get query without restoring"""
    loop = asyncio.get_event_loop()
    prepare_benchmark(n=1)
    q = Image.objects.filter(name="Image 0").query("select")

    async def task():
        async with Image.objects.connection() as conn:
            cursor = await conn.execute(q)
            row = cursor.fetchone()._asdict()
            assert row["name"] == "Image 0"
            # No restore

    benchmark(lambda: loop.run_until_complete(task()))


@pytest.mark.benchmark(group="sql-filter")
def test_benchmark_filter(db, benchmark):
    """Do a filter query where no items are in the cache"""
    loop = asyncio.get_event_loop()
    prepare_benchmark(n=1000)
    Image.objects.cache.clear()

    async def task():
        results = await Image.objects.filter(alpha__ne=0)
        assert len(results) == 996

    benchmark(lambda: loop.run_until_complete(task()))


@pytest.mark.benchmark(group="sql-filter")
def test_benchmark_filter_cached(db, benchmark):
    """Do a filter query where all items are in the cache"""
    loop = asyncio.get_event_loop()
    images = prepare_benchmark(n=1000)
    assert images

    async def task():
        results = await Image.objects.filter(alpha__ne=0)
        assert len(results) == 996

    benchmark(lambda: loop.run_until_complete(task()))


@pytest.mark.benchmark(group="sql-filter")
def test_benchmark_filter_raw(db, benchmark):
    """Do a raw filter query where no items are in the cache"""
    loop = asyncio.get_event_loop()
    prepare_benchmark(n=1000)
    Image.objects.cache.clear()
    q = Image.objects.filter(alpha__ne=0).query("select")

    async def task():
        async with Image.objects.connection() as conn:
            cursor = await conn.execute(q)
            results = [await Image.restore(row) for row in cursor.fetchall()]
            assert len(results) == 996

    benchmark(lambda: loop.run_until_complete(task()))


@pytest.mark.benchmark(group="sql-filter")
def test_benchmark_filter_raw_cached(db, benchmark):
    """Do a raw filter query where all items are in the cache"""
    loop = asyncio.get_event_loop()
    images = prepare_benchmark(n=1000)
    assert images
    # Image.objects.cache.clear()
    q = Image.objects.filter(alpha__ne=0).query("select")

    async def task():
        async with Image.objects.connection() as conn:
            cursor = await conn.execute(q)
            results = [await Image.restore(row) for row in cursor.fetchall()]
            assert len(results) == 996

    benchmark(lambda: loop.run_until_complete(task()))


@pytest.mark.benchmark(group="sql-filter")
def test_benchmark_filter_raw_row(db, benchmark):
    """Do a raw filter query without restoring item from rows"""
    loop = asyncio.get_event_loop()
    prepare_benchmark(n=1000)
    # Image.objects.cache.clear()
    q = Image.objects.filter(alpha__ne=0).query("select")

    async def task():
        async with Image.objects.connection() as conn:
            cursor = await conn.execute(q)
            # No restore
            results = cursor.fetchall()
            assert len(results) == 996

    benchmark(lambda: loop.run_until_complete(task()))


@pytest.mark.benchmark(group="sql-build-query")
def test_benchmark_filter_related_query(db, benchmark):
    def query():
        Page.objects.filter(author__name="Tom", status="live").query("select")

    benchmark(query)


@pytest.mark.benchmark(group="sql-build-query")
def test_benchmark_filter_query(db, benchmark):
    def query():
        Page.objects.filter(status="live").query("select")

    benchmark(query)


@pytest.mark.benchmark(group="sql-build-query")
def test_benchmark_filter_query_ordered(db, benchmark):
    def query():
        Page.objects.filter(status="live").order_by("last_updated").query("select")

    benchmark(query)
