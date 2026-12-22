// Apple Metal backend for Ashen Core. Draw passes adapted from renderer.py,
// Copyright 2026 Nick, Apache-2.0. See Ashen Core/NOTICE and LICENSE.txt.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace {

constexpr NSUInteger viewBytes = (3 * 16 + 7 * 4) * sizeof(float);
constexpr MTLPixelFormat colorFormat = MTLPixelFormatRGBA8Unorm;
constexpr MTLPixelFormat depthFormat = MTLPixelFormatDepth32Float;
constexpr MTLPixelFormat slopeFormat = MTLPixelFormatRG16Float;
using Texture = id<MTLTexture>;
using Pipeline = id<MTLRenderPipelineState>;
using Command = id<MTLCommandBuffer>;
using Encoder = id<MTLRenderCommandEncoder>;
using Buffer = id<MTLBuffer>;

void check(id object, const char *what, NSError *error = nil) {
    if (!object) throw std::runtime_error(error ? error.localizedDescription.UTF8String : what);
}

struct CoreRenderer {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    id<MTLDepthStencilState> depthWrite;
    id<MTLComputePipelineState> pack;
    Pipeline caster, sky, surface, mirrorSky, mirrorSurface;
    Texture shadow, slopes, color, depth, msaa, mirror, mirrorDepth, dummy;
    Buffer readback, vertices, casters;
    NSUInteger width, height, samples;

    Texture texture(MTLPixelFormat format, NSUInteger w, NSUInteger h, NSUInteger count = 1,
                    bool transient = false) {
        auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                    width:w height:h mipmapped:NO];
        if (count > 1) {
            desc.textureType = MTLTextureType2DMultisample;
            desc.sampleCount = count;
        }
        desc.storageMode = transient && [device supportsFamily:MTLGPUFamilyApple1]
                         ? MTLStorageModeMemoryless : MTLStorageModePrivate;
        desc.usage = transient ? MTLTextureUsageRenderTarget :
                     (MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead);
        Texture tex = [device newTextureWithDescriptor:desc];
        check(tex, "Metal texture allocation failed. Reduce target size or sample count.");
        return tex;
    }

    Pipeline pipeline(NSString *vertex, NSString *fragment, MTLPixelFormat format, NSUInteger count) {
        auto desc = [MTLRenderPipelineDescriptor new];
        desc.label = fragment;
        desc.vertexFunction = [library newFunctionWithName:vertex];
        desc.fragmentFunction = [library newFunctionWithName:fragment];
        desc.colorAttachments[0].pixelFormat = format;
        desc.depthAttachmentPixelFormat = depthFormat;
        desc.rasterSampleCount = count;
        NSError *error = nil;
        Pipeline result = [device newRenderPipelineStateWithDescriptor:desc error:&error];
        check(result, "Could not create Core render pipeline", error);
        return result;
    }

    CoreRenderer(unsigned w, unsigned h, unsigned size, unsigned count, const char *source)
    : width(w), height(h), samples(count) {
        device = MTLCreateSystemDefaultDevice();
        check(device, "Metal device unavailable");
        if (![device supportsTextureSampleCount:samples])
            throw std::runtime_error("Requested MSAA sample count is unavailable on this GPU");
        if (width * height * 3 > device.maxBufferLength)
            throw std::runtime_error("Output exceeds this GPU's buffer limit");
        queue = [device newCommandQueue];
        check(queue, "Could not create Metal queue");
        NSError *error = nil;
        library = [device newLibraryWithSource:[NSString stringWithUTF8String:source]
                                      options:nil error:&error];
        check(library, "Could not compile Core.metal", error);
        caster = pipeline(@"coreCaster", @"coreSlope", slopeFormat, 1);
        sky = pipeline(@"coreBackground", @"coreSky", colorFormat, samples);
        surface = pipeline(@"coreGeometry", @"coreSurface", colorFormat, samples);
        pack = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"corePack"]
                                                     error:&error];
        check(pack, "Could not create RGB packing pipeline", error);
        auto ds = [MTLDepthStencilDescriptor new];
        ds.depthCompareFunction = MTLCompareFunctionLess;
        ds.depthWriteEnabled = YES;
        depthWrite = [device newDepthStencilStateWithDescriptor:ds];
        check(depthWrite, "Could not create depth state");
        shadow = texture(depthFormat, size, size);
        slopes = texture(slopeFormat, size, size);
        color = texture(colorFormat, w, h);
        depth = texture(depthFormat, w, h, samples, true);
        if (samples > 1) msaa = texture(colorFormat, w, h, samples, true);
        dummy = texture(colorFormat, 1, 1);
        readback = [device newBufferWithLength:width * height * 3 options:MTLResourceStorageModeShared];
        check(readback, "Could not allocate RGB readback buffer");
    }

    void upload(Buffer __strong &dst, const float *src, NSUInteger bytes) {
        if (!bytes) return;
        if (bytes > device.maxBufferLength) throw std::runtime_error("Geometry exceeds GPU buffer size");
        if (!dst || dst.length < bytes) {
            dst = [device newBufferWithLength:bytes
                                     options:MTLResourceStorageModeShared | MTLResourceCPUCacheModeWriteCombined];
            check(dst, "Geometry upload failed");
        }
        std::memcpy(dst.contents, src, bytes);
    }

    Encoder begin(Command cmd, Texture target, Texture z, Texture resolve, bool storeDepth) {
        auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
        auto attachment = pass.colorAttachments[0];
        attachment.texture = target;
        attachment.loadAction = storeDepth ? MTLLoadActionClear : MTLLoadActionDontCare;
        attachment.clearColor = MTLClearColorMake(0, 0, 0, 0);
        attachment.storeAction = resolve ? MTLStoreActionMultisampleResolve : MTLStoreActionStore;
        if (resolve) attachment.resolveTexture = resolve;
        pass.depthAttachment.texture = z;
        pass.depthAttachment.loadAction = MTLLoadActionClear;
        pass.depthAttachment.clearDepth = 1;
        pass.depthAttachment.storeAction = storeDepth ? MTLStoreActionStore : MTLStoreActionDontCare;
        Encoder e = [cmd renderCommandEncoderWithDescriptor:pass];
        check(e, "Could not encode Core render pass");
        return e;
    }

    void drawView(Command cmd, const float *view, NSUInteger count, bool reflected) {
        Encoder e = reflected ? begin(cmd, mirror, mirrorDepth, nil, false) :
                    begin(cmd, samples > 1 ? msaa : color, depth, msaa ? color : nil, false);
        e.label = reflected ? @"Core reflected view" : @"Core camera";
        [e setRenderPipelineState:reflected ? mirrorSky : sky];
        [e setFragmentBytes:view length:viewBytes atIndex:1];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        if (count) {
            [e setDepthStencilState:depthWrite];
            [e setRenderPipelineState:reflected ? mirrorSurface : surface];
            [e setVertexBuffer:vertices offset:0 atIndex:0];
            [e setVertexBytes:view length:viewBytes atIndex:1];
            [e setFragmentTexture:shadow atIndex:0];
            [e setFragmentTexture:slopes atIndex:1];
            [e setFragmentTexture:(!reflected && mirror) ? mirror : dummy atIndex:2];
            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:count];
        }
        [e endEncoding];
    }

    void draw(const float *data, NSUInteger count, const float *points, NSUInteger n,
              const float *view, const float *reflected, unsigned char *rgb) {
        upload(vertices, data, count * 15 * sizeof(float));
        upload(casters, points, n * 3 * sizeof(float));
        Command cmd = [queue commandBuffer];
        check(cmd, "No Metal command buffer");
        Encoder e = begin(cmd, slopes, shadow, nil, true);
        e.label = @"Core shadow and caster slope";
        if (n) {
            [e setRenderPipelineState:caster];
            [e setDepthStencilState:depthWrite];
            [e setVertexBuffer:casters offset:0 atIndex:0];
            [e setVertexBytes:view length:viewBytes atIndex:1];
            [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:n];
        }
        [e endEncoding];
        if (reflected) {
            if (!mirror) {
                NSUInteger mw = MAX(1ul, width / 2), mh = MAX(1ul, height / 2);
                mirrorSky = samples == 1 ? sky : pipeline(@"coreBackground", @"coreSky", colorFormat, 1);
                mirrorSurface = samples == 1 ? surface : pipeline(@"coreGeometry", @"coreSurface", colorFormat, 1);
                mirrorDepth = texture(depthFormat, mw, mh, 1, true);
                mirror = texture(colorFormat, mw, mh);
            }
            drawView(cmd, reflected, count, true);
        }
        drawView(cmd, view, count, false);

        auto compute = [cmd computeCommandEncoder];
        check(compute, "Could not encode RGB output");
        [compute setComputePipelineState:pack];
        [compute setTexture:color atIndex:0];
        [compute setBytes:view length:viewBytes atIndex:1];
        [compute setBuffer:readback offset:0 atIndex:0];
        [compute dispatchThreads:MTLSizeMake(width, height, 1)
           threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [compute endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted)
            check(nil, "Core Metal command failed", cmd.error);
        std::memcpy(rgb, readback.contents, width * height * 3);
    }
};

} // namespace

extern "C" void *ashen_core_create(unsigned w, unsigned h, unsigned shadow, unsigned samples,
                                   const char *source, char *name, size_t length) {
    @autoreleasepool {
        try {
            auto renderer = std::make_unique<CoreRenderer>(w, h, shadow, samples, source);
            std::snprintf(name, length, "%s", renderer->device.name.UTF8String);
            return renderer.release();
        } catch (const std::exception &e) {
            std::snprintf(name, length, "%s", e.what());
            return nullptr;
        }
    }
}

extern "C" int ashen_core_draw(void *handle, const float *data, size_t count,
                              const float *points, size_t n, const float *view,
                              const float *reflected, unsigned char *rgb, char *error, size_t length) {
    @autoreleasepool {
        try {
            static_cast<CoreRenderer *>(handle)->draw(data, count, points, n, view, reflected, rgb);
            return 0;
        } catch (const std::exception &e) {
            std::snprintf(error, length, "%s", e.what());
            return -1;
        }
    }
}

extern "C" void ashen_core_close(void *handle) {
    @autoreleasepool { delete static_cast<CoreRenderer *>(handle); }
}
