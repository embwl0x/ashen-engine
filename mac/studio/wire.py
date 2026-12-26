"""What processes say to one another, and what they keep for one another. A word is laid out in a piece of memory both see, its
arrays as they are, so whoever reads it copies nothing. That piece has no name and is never left behind. Through the socket goes
only the file, which always fits, so nobody ever waits to be heard."""
import io
import mmap
import os
import pickle
import socket
import struct

HEAD = struct.Struct("<QQ")                  # where the words begin, and where they end
names = {}                                   # id of a thing that other processes can look up: how to get it there


class Pickler(pickle.Pickler):
    def reducer_override(self, thing):
        return names.get(id(thing), NotImplemented)


def words(thing):
    """What a thing is made of: its arrays, and the rest as bytes."""
    raws, out = [], io.BytesIO()
    Pickler(out, 5, buffer_callback=lambda b: raws.append(b.raw())).dump(thing)
    return raws, out.getbuffer()


def lay(raws, rest, room):
    """Where everything goes, and how to put it into the file or memory that room(size) gives."""
    spots, end = [], 64
    for raw in raws:
        spots.append((end, end+raw.nbytes))
        end += -(-raw.nbytes//64)*64
    head = pickle.dumps(spots)
    size = end+8+len(head)+len(rest)
    with room(size) as out:
        out.write(HEAD.pack(end, size))
        for (at, _), raw in zip(spots, raws):
            out.seek(at)
            out.write(raw)
        out.seek(end)
        for part in (len(head).to_bytes(8), head, rest): out.write(part)


def read(file, access=mmap.ACCESS_READ):
    """What was laid into a file. Its arrays stay there, and the system fetches or drops them as it likes."""
    page = memoryview(mmap.mmap(file, os.fstat(file).st_size, trackfd=False, access=access))
    end, size = HEAD.unpack(page[:HEAD.size])
    rest = end+8+int.from_bytes(page[end:end+8])
    return pickle.loads(page[rest:size], buffers=[page[a:b] for a, b in pickle.loads(page[end+8:rest])])


def pack(*what):
    raws, rest = words(what)
    if hasattr(os, "memfd_create"):
        file = os.memfd_create("ashen")
    else:
        import _posixshmem
        name = "/ashen-"+os.urandom(8).hex()
        file = _posixshmem.shm_open(name, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
        _posixshmem.shm_unlink(name)

    def room(size):
        os.ftruncate(file, size)
        return mmap.mmap(file, size, trackfd=False)
    try:
        lay(raws, rest, room)
    except BaseException:
        os.close(file)
        raise
    return file


def say(to, *what):
    file = pack(*what)
    try:
        socket.send_fds(to, [b"."], [file])
    finally:
        os.close(file)


def hear(of, access=mmap.ACCESS_WRITE):
    _, files, _, _ = socket.recv_fds(of, 1, 1)
    if not files: raise EOFError
    try:
        return read(files[0], access)
    finally:
        os.close(files[0])
