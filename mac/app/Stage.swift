import AppKit
import AVFoundation

/// A take in place on the stage: its picture, and its film while that plays.
final class Pane {
    let layer = CALayer(), picture = CALayer(), screen = AVPlayerLayer()
    var size = CGSize(width: 16, height: 9)
    var take: Take?
    private(set) var player: AVPlayer?
    private var ready: NSKeyValueObservation?, ended: NSObjectProtocol?

    init() {
        for l in [picture, screen] {
            l.contentsGravity = .resize
            l.minificationFilter = .trilinear
            l.actions = Pane.still
            layer.addSublayer(l)
        }
        screen.videoGravity = .resize
        screen.isHidden = true
        layer.actions = Pane.still
        layer.masksToBounds = true
    }
    deinit { stop() }

    static let still: [String: CAAction] = ["bounds": NSNull(), "position": NSNull(), "contents": NSNull(), "opacity": NSNull(), "hidden": NSNull(), "transform": NSNull(), "sublayers": NSNull()]

    func place(_ rect: CGRect) {
        layer.frame = rect
        picture.frame = layer.bounds
        screen.frame = layer.bounds
    }

    func load(_ take: Take, muted: Bool, over: @escaping () -> Void) {
        stop()
        let player = AVPlayer(url: take.url)
        player.isMuted = muted
        player.actionAtItemEnd = .pause
        player.preventsDisplaySleepDuringVideoPlayback = false
        self.player = player
        screen.player = player
        ready = screen.observe(\.isReadyForDisplay) { [weak self] screen, _ in
            if screen.isReadyForDisplay { DispatchQueue.main.async { self?.screen.isHidden = false } }
        }
        ended = NotificationCenter.default.addObserver(forName: .AVPlayerItemDidPlayToEndTime, object: player.currentItem, queue: .main) { _ in over() }
    }

    /// Back to the still picture, over the last frame of the film.
    func rest() {
        guard let image = picture.contents, !screen.isHidden else { return }
        let cover = CALayer()
        cover.contents = image
        cover.contentsGravity = .resize
        cover.minificationFilter = .trilinear
        cover.frame = layer.bounds
        layer.addSublayer(cover)
        CATransaction.begin()
        CATransaction.setCompletionBlock { [weak self] in self?.screen.isHidden = true; cover.removeFromSuperlayer() }
        cover.add(.fade(0, 1, 0.9), forKey: nil)
        CATransaction.commit()
    }

    func wake() { screen.isHidden = !screen.isReadyForDisplay }

    func stop() {
        ready = nil
        if let ended { NotificationCenter.default.removeObserver(ended) }
        ended = nil
        player?.pause()
        player?.replaceCurrentItem(with: nil)
        player = nil
        screen.player = nil
        screen.isHidden = true
    }
}

extension CAAnimation {
    static let calm = CAMediaTimingFunction(controlPoints: 0.3, 0, 0.15, 1)

    static func fade(_ from: Double, _ to: Double, _ seconds: Double, after: Double = 0) -> CABasicAnimation {
        let a = CABasicAnimation(keyPath: "opacity")
        a.fromValue = from; a.toValue = to; a.duration = seconds
        a.beginTime = after > 0 ? CACurrentMediaTime()+after : 0
        a.fillMode = .both
        a.timingFunction = calm
        return a
    }
}

/// The picture, edge to edge, in a dark room that it lights itself.
final class Stage: NSView {
    enum Way { case arrive, swap, step }                 // a new take, the end of what was drawn live, and leafing through

    var pointed: ((CGPoint, CGPoint) -> Void)?           // the spot in the picture from 0 to 1, and where that is in the view
    var moved: (() -> Void)?
    var finished: (() -> Void)?
    var framed: (() -> Void)?                            // the picture moved inside the view

    private(set) var pane = Pane(), other: Pane?
    private let ground = CALayer(), shade = CAGradientLayer(), panes = CALayer(), glow = CALayer()
    private let mask = CALayer(), line = CALayer(), knob = CALayer(), arrows = CALayer()
    private let loader = DispatchQueue(label: "ashen.stage", qos: .userInteractive)
    private var turn = 0, split = 0.5, lit: CGImage?
    private(set) var zoom = 1.0
    private var pan = CGPoint.zero, dragging = false, down: CGPoint?, tap: DispatchWorkItem?

    override init(frame: NSRect) {
        super.init(frame: frame)
        let root = CALayer()
        root.backgroundColor = CGColor(srgbRed: 0.035, green: 0.035, blue: 0.04, alpha: 1)
        root.masksToBounds = true
        layer = root
        wantsLayer = true
        ground.contentsGravity = .resize
        ground.opacity = 0.42
        shade.type = .radial
        shade.startPoint = CGPoint(x: 0.5, y: 0.5)
        shade.endPoint = CGPoint(x: 1.15, y: 1.25)
        shade.colors = [CGColor(gray: 0, alpha: 0.1), CGColor(gray: 0, alpha: 0.42), CGColor(gray: 0, alpha: 0.82)]
        shade.locations = [0, 0.5, 1]
        glow.contentsGravity = .resize
        glow.opacity = 0
        mask.backgroundColor = .white
        line.backgroundColor = CGColor(gray: 1, alpha: 0.9)
        line.shadowOpacity = 0.5; line.shadowRadius = 6; line.shadowOffset = .zero
        knob.backgroundColor = CGColor(gray: 1, alpha: 0.95)
        knob.shadowOpacity = 0.35; knob.shadowRadius = 8; knob.shadowOffset = .zero
        arrows.contentsGravity = .center
        for l in [ground, shade, panes, glow, mask, line, knob, arrows] { l.actions = Pane.still }
        for l in [ground, shade, panes, glow, line, knob] { root.addSublayer(l) }
        knob.addSublayer(arrows)
        panes.addSublayer(pane.layer)
        line.isHidden = true; knob.isHidden = true
        setAccessibilityElement(true)
        setAccessibilityRole(.image)
    }
    required init?(coder: NSCoder) { fatalError() }

    override var isFlipped: Bool { true }
    override var acceptsFirstResponder: Bool { true }
    override func acceptsFirstMouse(for event: NSEvent?) -> Bool { true }
    private var scale: CGFloat { window?.backingScaleFactor ?? 2 }

    // Where things stand.

    override func layout() {
        super.layout()
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        ground.frame = bounds.insetBy(dx: -bounds.width*0.06, dy: -bounds.height*0.06)
        shade.frame = bounds
        panes.frame = bounds
        arrange()
        CATransaction.commit()
    }

    /// The whole picture as large as it goes. One that is nearly the shape of the window fills it.
    func fit(_ size: CGSize) -> CGRect {
        guard bounds.width > 0, size.width > 0 else { return bounds }
        let w = bounds.width/size.width, h = bounds.height/size.height
        let s = (isLong(size) ? min(w*0.62, 1.2) : max(w, h)/min(w, h) < 1.035 ? max(w, h) : min(w, h))*zoom
        let full = CGSize(width: size.width*s, height: size.height*s)
        return CGRect(x: (bounds.width-full.width)/2+pan.x, y: (bounds.height-full.height)/2+pan.y, width: full.width, height: full.height)
    }

    /// A sheet far taller than any film is read from the top, like a page.
    private func isLong(_ size: CGSize) -> Bool { other == nil && size.height > size.width*1.9 && bounds.width/size.width*0.62 > bounds.height/size.height }

    private func arrange() {
        if zoom == 1, isLong(pane.size) { hold() }
        if zoom == 1, !isLong(pane.size) { pan = .zero }
        pane.place(fit(pane.size))
        if let other {
            other.place(fit(other.size))
            let x = bounds.width*split
            mask.frame = CGRect(x: x-other.layer.frame.minX, y: -other.layer.frame.minY, width: bounds.width-x, height: bounds.height)
            line.frame = CGRect(x: x-0.75, y: 0, width: 1.5, height: bounds.height)
            knob.frame = CGRect(x: x-15, y: bounds.height/2-15, width: 30, height: 30)
            knob.cornerRadius = 15
            arrows.frame = knob.bounds
        }
        framed?()
    }

    /// Where a spot of the picture is in the view.
    func place(of spot: CGPoint, in take: Take) -> CGPoint {
        let r = (other?.take?.path == take.path ? other! : pane).layer.frame
        return CGPoint(x: r.minX+spot.x*r.width, y: r.minY+spot.y*r.height)
    }

    /// Which of the two pictures a point of the view is in.
    func pane(at p: CGPoint) -> Pane? { other != nil && p.x > bounds.width*split ? other : pane }

    // What is on.

    func show(_ take: Take, _ way: Way, muted: Bool, plays: Bool, then: (() -> Void)? = nil) {
        turn += 1
        let mine = turn, side = Int(max(bounds.width, bounds.height, 640)*scale)
        loader.async { [self] in
            guard mine == turn else { return }
            let first = take.isFilm && plays ? Pixels.frame(take.media, at: 0, side: side) : nil
            guard let image = Pixels.still(take, side: side), let light = Pixels.light(image) else { return }
            DispatchQueue.main.async { [self] in
                guard mine == turn else { return }
                let fresh = Pane()
                fresh.take = take
                fresh.size = CGSize(width: max(1, take.width), height: max(1, take.height))
                fresh.picture.contents = image
                if take.isFilm {
                    fresh.load(take, muted: muted) { [weak self, weak fresh] in fresh?.rest(); self?.finished?() }
                    if let first {                                       // the film begins where it begins, and its poster waits below
                        let cover = CALayer()
                        cover.contents = first
                        cover.contentsGravity = .resize
                        cover.actions = Pane.still
                        fresh.picture.addSublayer(cover)
                        cover.frame = CGRect(origin: .zero, size: fit(fresh.size).size)
                        cover.autoresizingMask = [.layerWidthSizable, .layerHeightSizable]
                        DispatchQueue.main.asyncAfter(deadline: .now()+2) { cover.removeFromSuperlayer() }
                    }
                }
                if way != .swap { zoom = 1; pan = CGPoint(x: 0, y: 1e6) }          // the top of a long one
                bring(fresh, light, way)
                then?()
            }
        }
    }

    /// The newest frame of what is being drawn. The first one arrives like any take.
    func show(frame path: String, size: CGSize, first: Bool) {
        turn += 1
        let mine = turn
        loader.async { [self] in
            guard mine == turn, let image = Pixels.picture(path, side: 1600), let light = Pixels.light(image) else { return }
            DispatchQueue.main.async { [self] in
                guard mine == turn else { return }
                if first || pane.take != nil {
                    let fresh = Pane()
                    fresh.size = size
                    fresh.picture.contents = image
                    zoom = 1; pan = CGPoint(x: 0, y: 1e6)
                    bring(fresh, light, .arrive)
                } else {
                    let a = CATransition()
                    a.type = .fade; a.duration = 0.5; a.timingFunction = CAMediaTimingFunction(name: .linear)
                    pane.picture.add(a, forKey: "frame")
                    pane.picture.contents = image
                    light_(light.room, 1.2)
                }
            }
        }
    }

    func clear() {
        turn += 1
        pane.stop()
        pane.layer.removeFromSuperlayer()
        pane = Pane()
        panes.addSublayer(pane.layer)
        ground.contents = nil
    }

    /// Light comes first and the picture after it, the way a room looks when a lamp goes on.
    private func bring(_ fresh: Pane, _ light: (room: CGImage, glow: CGImage), _ way: Way) {
        let old = pane
        pane = fresh
        CATransaction.begin()
        CATransaction.setDisableActions(true)
        CATransaction.setCompletionBlock { old.stop(); old.layer.removeFromSuperlayer() }
        panes.insertSublayer(fresh.layer, above: old.layer)
        arrange()
        let calm = !NSWorkspace.shared.accessibilityDisplayShouldReduceMotion
        old.layer.opacity = 0
        switch way {
        case .arrive:
            fresh.layer.add(CAAnimation.fade(0, 1, 0.9, after: 0.34), forKey: "in")
            old.layer.add(CAAnimation.fade(1, 0, 0.5), forKey: "out")
            if calm {
                let grow = CABasicAnimation(keyPath: "transform.scale")
                grow.fromValue = 1.018; grow.toValue = 1; grow.duration = 1.5
                grow.timingFunction = CAMediaTimingFunction(controlPoints: 0.1, 0.7, 0.1, 1)
                fresh.layer.add(grow, forKey: "grow")
                glow.contents = light.glow
                let r = fit(fresh.size)
                glow.frame = r.insetBy(dx: -r.width/2, dy: -r.height/2)
                let shine = CAKeyframeAnimation(keyPath: "opacity")
                shine.values = [0, 1, 0]; shine.keyTimes = [0, 0.32, 1]; shine.duration = 1.5
                shine.timingFunctions = [CAMediaTimingFunction(name: .easeOut), CAMediaTimingFunction(name: .easeInEaseOut)]
                glow.add(shine, forKey: "shine")
            }
            light_(light.room, 1.5)
        case .swap:
            fresh.layer.add(CAAnimation.fade(0, 1, 0.5), forKey: "in")
            old.layer.add(CAAnimation.fade(1, 0, 0.2, after: 0.45), forKey: "out")
            light_(light.room, 0.8)
        case .step:
            fresh.layer.add(CAAnimation.fade(0, 1, 0.13), forKey: "in")
            old.layer.add(CAAnimation.fade(1, 0, 0.13, after: old.size == fresh.size ? 0.1 : 0), forKey: "out")
            light_(light.room, 0.4)
        }
        CATransaction.commit()
    }

    private func light_(_ image: CGImage, _ seconds: Double) {
        let a = CATransition()
        a.type = .fade; a.duration = seconds; a.timingFunction = CAAnimation.calm
        ground.add(a, forKey: "light")
        ground.contents = image
    }

    // Two takes side by side.

    func compare(_ take: Take?) {
        other?.stop()
        other?.layer.removeFromSuperlayer()
        other = nil
        line.isHidden = take == nil
        knob.isHidden = take == nil
        guard let take else { return }
        let side = Int(max(bounds.width, bounds.height)*scale), fresh = Pane()
        fresh.take = take
        fresh.size = CGSize(width: max(1, take.width), height: max(1, take.height))
        fresh.layer.backgroundColor = nil
        fresh.layer.mask = mask
        fresh.layer.masksToBounds = false
        other = fresh
        panes.addSublayer(fresh.layer)
        if take.isFilm { fresh.load(take, muted: true) { [weak fresh] in fresh?.rest() } }
        arrows.contents = NSImage(systemSymbolName: "chevron.left.chevron.right", accessibilityDescription: nil)?
            .withSymbolConfiguration(.init(pointSize: 10, weight: .bold).applying(.init(paletteColors: [NSColor(white: 0.1, alpha: 1)])))
        needsLayout = true
        loader.async {
            let image = Pixels.still(take, side: side)
            DispatchQueue.main.async { fresh.picture.contents = image }
        }
    }

    func divide(at x: Double) { split = min(0.985, max(0.015, x)); needsLayout = true }

    // Films.

    var players: [AVPlayer] { [pane.player, other?.player].compactMap { $0 } }

    func play(_ on: Bool) {
        guard on else { players.forEach { $0.pause() }; return }
        if let p = pane.player, let length = p.currentItem?.duration.seconds, length.isFinite, p.currentTime().seconds >= length-0.05 { seek(0) }
        pane.wake(); other?.wake()
        players.forEach { $0.play() }
    }

    func seek(_ time: Double) {
        pane.wake(); other?.wake()
        for p in players { p.seek(to: CMTime(seconds: time, preferredTimescale: 6000), toleranceBefore: .zero, toleranceAfter: .zero) }
    }

    // Hands.

    func zoom(to new: Double, around p: CGPoint? = nil) {
        let p = p ?? CGPoint(x: bounds.midX, y: bounds.midY), was = zoom
        zoom = min(12, max(1, new))
        let k = zoom/was, c = CGPoint(x: bounds.midX, y: bounds.midY)
        pan = CGPoint(x: (p.x-c.x)*(1-k)+pan.x*k, y: (p.y-c.y)*(1-k)+pan.y*k)
        hold()
        needsLayout = true
        sharpen()
    }

    /// The picture does not leave its window.
    private func hold() {
        if zoom <= 1.001 { zoom = 1; if !isLong(pane.size) { pan = .zero; return } }
        let here = pan
        pan = .zero
        let r = fit(pane.size), x = max(0, (r.width-bounds.width)/2), y = max(0, (r.height-bounds.height)/2)
        pan = CGPoint(x: min(x, max(-x, here.x)), y: min(y, max(-y, here.y)))
    }

    /// Close up, the picture is read again with all its dots.
    private func sharpen() {
        for p in [pane, other].compactMap({ $0 }) {
            guard let take = p.take, !take.isFilm, let have = p.picture.contents else { continue }
            let want = min(Double(max(take.width, take.height)), max(p.layer.frame.width, p.layer.frame.height)*scale)
            if Double(max((have as! CGImage).width, (have as! CGImage).height)) < want*0.8 {
                loader.async {
                    let image = Pixels.picture(take.media, side: Int(want))
                    DispatchQueue.main.async { p.picture.contents = image }
                }
            }
        }
    }

    override func magnify(with event: NSEvent) { zoom(to: zoom*(1+event.magnification), around: convert(event.locationInWindow, from: nil)) }

    override func scrollWheel(with event: NSEvent) {
        guard zoom > 1 || isLong(pane.size) else { return }
        pan.x += event.scrollingDeltaX; pan.y += event.scrollingDeltaY
        hold(); needsLayout = true
    }

    private func onLine(_ p: CGPoint) -> Bool { other != nil && abs(p.x-bounds.width*split) < 18 }

    override func mouseDown(with event: NSEvent) {
        let p = convert(event.locationInWindow, from: nil)
        tap?.cancel()
        if p.y < 44, other == nil || !onLine(p) {
            if event.clickCount == 2 { window?.performZoom(nil) } else { window?.performDrag(with: event) }
            return
        }
        down = p
        dragging = onLine(p)
    }

    override func mouseDragged(with event: NSEvent) {
        guard let from = down else { return }
        let p = convert(event.locationInWindow, from: nil)
        if dragging { divide(at: p.x/bounds.width) }
        else if zoom > 1 { pan.x += event.deltaX; pan.y += event.deltaY; hold(); needsLayout = true; if hypot(p.x-from.x, p.y-from.y) > 4 { down = CGPoint(x: -99, y: -99) } }
        else if hypot(p.x-from.x, p.y-from.y) > 4 { down = nil; window?.performDrag(with: event) }
        moved?()
    }

    override func mouseUp(with event: NSEvent) {
        defer { down = nil; dragging = false }
        guard let down, down.x > -90, !dragging else { return }
        let p = convert(event.locationInWindow, from: nil)
        if event.clickCount == 2 {
            let full = Double(pane.size.width)/Double(max(1, fit(pane.size).width/zoom))/scale
            zoom(to: zoom > 1.01 ? 1 : max(2, full), around: p)
            return
        }
        guard event.clickCount == 1 else { return }
        let work = DispatchWorkItem { [self] in
            let r = (pane(at: p) ?? pane).layer.frame
            guard r.contains(p) else { pointed?(CGPoint(x: -1, y: -1), p); return }
            pointed?(CGPoint(x: (p.x-r.minX)/r.width, y: (p.y-r.minY)/r.height), p)
        }
        tap = work
        DispatchQueue.main.asyncAfter(deadline: .now()+NSEvent.doubleClickInterval*0.6, execute: work)
    }

    override func updateTrackingAreas() {
        trackingAreas.forEach(removeTrackingArea)
        addTrackingArea(NSTrackingArea(rect: .zero, options: [.mouseMoved, .activeAlways, .inVisibleRect, .cursorUpdate], owner: self))
        super.updateTrackingAreas()
    }
    override func mouseMoved(with event: NSEvent) {
        (onLine(convert(event.locationInWindow, from: nil)) ? NSCursor.resizeLeftRight : NSCursor.arrow).set()
        super.mouseMoved(with: event)
    }
    override func cursorUpdate(with event: NSEvent) {}
}
