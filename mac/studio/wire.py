"""What two processes say to one another. Each word lies in a piece of memory both see, which has no name and so is never left
behind. Through the socket go only its two sizes and the file, which always fits, so nobody ever waits to be heard."""
import mmap
import os
import pickle
import socket
import struct

HEAD = struct.Struct("<QQ")


def pack(*what):
    raws, spots, end = [], [], 0
    words = pickle.dumps(what, 5, buffer_callback=lambda b: raws.append(b.raw()))
    for raw in raws:
        spots.append((end, end+raw.nbytes))
        end += -(-raw.nbytes//64)*64
    words = pickle.dumps((spots, words))
    if hasattr(os, "memfd_create"):
        file = os.memfd_create("ashen")
    else:
        import _posixshmem
        name = "/ashen-"+os.urandom(8).hex()
        file = _posixshmem.shm_open(name, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
        _posixshmem.shm_unlink(name)
    try:
        os.ftruncate(file, end+len(words))
        with mmap.mmap(file, end+len(words), trackfd=False) as page:
            page[end:] = words
            for (a, b), raw in zip(spots, raws): page[a:b] = raw
    except BaseException:
        os.close(file)
        raise
    return HEAD.pack(end, len(words)), file


def say(to, *what):
    head, file = pack(*what)
    try:
        socket.send_fds(to, [head], [file])
    finally:
        os.close(file)


def hear(of, access=mmap.ACCESS_WRITE):
    head, files, _, _ = socket.recv_fds(of, HEAD.size, 1, socket.MSG_WAITALL)
    if not files: raise EOFError
    try:
        end, size = HEAD.unpack(head)
        page = memoryview(mmap.mmap(files[0], end+size, trackfd=False, access=access))
    finally:
        os.close(files[0])
    spots, words = pickle.loads(page[end:])
    return pickle.loads(words, buffers=[page[a:b] for a, b in spots])
