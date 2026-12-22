// Apple Metal backend for Ashen Core. Draw passes adapted from renderer.py,
// Copyright 2026 Nick, Apache-2.0. See Ashen Core/NOTICE and LICENSE.txt.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#import <VideoToolbox/VideoToolbox.h>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace {

constexpr NSUInteger viewBytes = (3 * 16 + 9 * 4) * sizeof(float);
enum Features : unsigned { Trace = 1, Bounce = 2, Linear = 4, PQ = 8, Film = 16, Accumulate = 32 };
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
    NSUInteger width, height, samples, outWidth, outHeight;
    const unsigned flags;
    MTLPixelFormat colorFormat;
    id<MTLFXSpatialScaler> scaler;
    Texture scaled, indirect, indirectMS, combined;
    id<MTLComputePipelineState> filter, integrate, highlights;
    Texture average, glow;
    id<MTLAccelerationStructure> acceleration;
    Buffer scratch;
    NSUInteger triangleCount = 0;
    unsigned builds = 0, tracedFrames = 0;
    static constexpr NSUInteger stride = 15 * sizeof(float);

    Texture texture(MTLPixelFormat format, NSUInteger w, NSUInteger h, NSUInteger count = 1,
                    bool transient = false, MTLTextureUsage extra = MTLTextureUsageUnknown) {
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
        desc.usage |= extra;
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
        if ((flags & Bounce) && format == colorFormat) {
            desc.colorAttachments[1].pixelFormat = MTLPixelFormatRGBA16Float;
            if ([fragment isEqualToString:@"coreSky"])
                desc.colorAttachments[1].writeMask = MTLColorWriteMaskNone;
        }
        desc.depthAttachmentPixelFormat = depthFormat;
        desc.rasterSampleCount = count;
        NSError *error = nil;
        Pipeline result = [device newRenderPipelineStateWithDescriptor:desc error:&error];
        check(result, "Could not create Core render pipeline", error);
        return result;
    }

    CoreRenderer(unsigned w, unsigned h, unsigned size, unsigned count, const char *source,
                 unsigned ow, unsigned oh, unsigned options)
    : width(w), height(h), samples(count), outWidth(ow), outHeight(oh), flags(options),
      colorFormat(flags & Linear ? MTLPixelFormatRGBA16Float : MTLPixelFormatRGBA8Unorm) {
        device = MTLCreateSystemDefaultDevice();
        check(device, "Metal device unavailable");
        if (![device supportsTextureSampleCount:samples])
            throw std::runtime_error("Requested MSAA sample count is unavailable on this GPU");
        if ((flags & Trace) && !device.supportsRaytracingFromRender)
            throw std::runtime_error("Ray tracing in render passes unavailable. Choose lighting=raster.");
        if (outWidth * outHeight * 3 > device.maxBufferLength)
            throw std::runtime_error("Output exceeds this GPU's buffer limit");
        queue = [device newCommandQueue];
        check(queue, "Could not create Metal queue");
        NSError *error = nil;
        auto optionsMSL = [MTLCompileOptions new];
        optionsMSL.preprocessorMacros = @{
            @"ASHEN_RT": @((flags & Trace) != 0 ? 1 : 0), @"ASHEN_GI": @((flags & Bounce) != 0 ? 1 : 0),
            @"ASHEN_LINEAR": @((flags & Linear) != 0 ? 1 : 0), @"ASHEN_PQ": @((flags & PQ) != 0 ? 1 : 0),
            @"ASHEN_FILM": @((flags & Film) != 0 ? 1 : 0)
        };
        library = [device newLibraryWithSource:[NSString stringWithUTF8String:source]
                                      options:optionsMSL error:&error];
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
        if (w != ow || h != oh) {
            if (![MTLFXSpatialScalerDescriptor supportsDevice:device])
                throw std::runtime_error("MetalFX spatial scaling unavailable. Choose scale=native.");
            auto desc = [MTLFXSpatialScalerDescriptor new];
            desc.colorTextureFormat = desc.outputTextureFormat = colorFormat;
            desc.colorProcessingMode = MTLFXSpatialScalerColorProcessingModeHDR;
            desc.inputWidth = w; desc.inputHeight = h;
            desc.outputWidth = ow; desc.outputHeight = oh;
            scaler = [desc newSpatialScalerWithDevice:device];
            check(scaler, "MetalFX could not create an HDR spatial scaler. Choose scale=native.");
            scaled = texture(colorFormat, ow, oh, 1, false, scaler.outputTextureUsage);
            scaler.inputContentWidth = w; scaler.inputContentHeight = h;
            scaler.outputTexture = scaled;
        }
        color = texture(colorFormat, w, h, 1, false, scaler.colorTextureUsage);
        if (flags & Accumulate) {
            average = texture(colorFormat,w,h,1,false,scaler.colorTextureUsage | MTLTextureUsageShaderWrite);
            integrate = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"coreIntegrate"]
                                                              error:&error];
            check(integrate, "Could not create shutter integration pipeline", error);
        }
        if (flags & Film) {
            auto desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                         width:(ow+1)/2 height:(oh+1)/2 mipmapped:YES];
            desc.storageMode = MTLStorageModePrivate;
            desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            glow = [device newTextureWithDescriptor:desc];
            check(glow, "Could not allocate highlight pyramid");
            highlights = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"coreHighlights"]
                                                               error:&error];
            check(highlights, "Could not create highlight pipeline", error);
        }
        if (flags & Bounce) {
            indirect = texture(MTLPixelFormatRGBA16Float, w, h);
            if (samples > 1) indirectMS = texture(MTLPixelFormatRGBA16Float, w, h, samples, true);
            combined = texture(colorFormat, w, h, 1, false, scaler.colorTextureUsage | MTLTextureUsageShaderWrite);
            filter = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"coreDenoise"]
                                                           error:&error];
            check(filter, "Could not create indirect lighting filter", error);
        }
        depth = texture(depthFormat, w, h, samples, true);
        if (samples > 1) msaa = texture(colorFormat, w, h, samples, true);
        dummy = texture(colorFormat, 1, 1);
        readback = [device newBufferWithLength:outWidth * outHeight * 3 options:MTLResourceStorageModeShared];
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

    // One world-space triangle stream. Retain the structure when a shot only moves the camera.
    void buildScene(Command cmd, NSUInteger count) {
        auto mesh = [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
        mesh.vertexBuffer = vertices;
        mesh.vertexStride = stride;
        mesh.triangleCount = count / 3;
        mesh.opaque = YES;
        auto desc = [MTLPrimitiveAccelerationStructureDescriptor descriptor];
        desc.geometryDescriptors = @[mesh];
        auto sizes = [device accelerationStructureSizesWithDescriptor:desc];
        if (!acceleration || acceleration.size < sizes.accelerationStructureSize)
            acceleration = [device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
        if (!scratch || scratch.length < sizes.buildScratchBufferSize)
            scratch = [device newBufferWithLength:MAX(sizes.buildScratchBufferSize, 256ul)
                                          options:MTLResourceStorageModePrivate];
        check(acceleration, "Cannot allocate ray tracing structure");
        check(scratch, "Cannot allocate ray tracing scratch memory");
        auto e = [cmd accelerationStructureCommandEncoder];
        check(e, "Cannot start ray tracing structure build");
        [e buildAccelerationStructure:acceleration descriptor:desc scratchBuffer:scratch scratchBufferOffset:0];
        [e endEncoding];
        ++builds;
    }

    Encoder begin(Command cmd, Texture target, Texture z, Texture resolve, bool storeDepth) {
        auto pass = [MTLRenderPassDescriptor renderPassDescriptor];
        auto attachment = pass.colorAttachments[0];
        attachment.texture = target;
        attachment.loadAction = storeDepth ? MTLLoadActionClear : MTLLoadActionDontCare;
        attachment.clearColor = MTLClearColorMake(0, 0, 0, 0);
        attachment.storeAction = resolve ? MTLStoreActionMultisampleResolve : MTLStoreActionStore;
        if (resolve) attachment.resolveTexture = resolve;
        if ((flags & Bounce) && !storeDepth) {
            auto gi = pass.colorAttachments[1];
            gi.texture = indirectMS ? indirectMS : indirect;
            gi.loadAction = MTLLoadActionClear;
            gi.clearColor = MTLClearColorMake(0, 0, 0, 0);
            gi.storeAction = indirectMS ? MTLStoreActionMultisampleResolve : MTLStoreActionStore;
            if (indirectMS) gi.resolveTexture = indirect;
        }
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
            if (flags & Trace) {
                [e setFragmentAccelerationStructure:acceleration atBufferIndex:2];
                [e setFragmentBuffer:vertices offset:0 atIndex:3];
                ++tracedFrames;
            }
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
        const bool trace = (flags & Trace) && count;
        // The host holds the exposure lock throughout. Later samples of a
        // frozen pose change the lens and pixel offset only. The previous
        // command buffer has completed and both shadow textures are stored.
        const bool repeat = integrate && view[20*4+3] > 0.f;
        bool cached = repeat || (trace && acceleration && count == triangleCount*3 &&
                      !std::memcmp(vertices.contents, data, count*stride));
        if (!cached) upload(vertices, data, count*stride);
        Command cmd = [queue commandBuffer];
        check(cmd, "No Metal command buffer");
        if (trace && !cached) {
            triangleCount = 0;
            buildScene(cmd, count);
        }
        if (!repeat) {
            upload(casters, points, n * 3 * sizeof(float));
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
        }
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

        Texture result = color;
        if (filter) {
            auto denoise = [cmd computeCommandEncoder];
            check(denoise, "Could not encode indirect lighting filter");
            [denoise setComputePipelineState:filter];
            [denoise setTexture:color atIndex:0];
            [denoise setTexture:indirect atIndex:1];
            [denoise setTexture:combined atIndex:2];
            [denoise dispatchThreads:MTLSizeMake(width, height, 1)
                threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [denoise endEncoding];
            result = combined;
        }
        if (integrate) {
            auto acc = [cmd computeCommandEncoder];
            check(acc, "Could not encode shutter integration");
            [acc setComputePipelineState:integrate];
            [acc setTexture:result atIndex:0];
            [acc setTexture:average atIndex:1];
            [acc setBytes:view length:viewBytes atIndex:1];
            [acc dispatchThreads:MTLSizeMake(width,height,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];
            [acc endEncoding];
            result = average;
            // Do not run scaling, grading or readback until the last sample.
            if (!rgb) {
                [cmd commit];
                [cmd waitUntilCompleted];
                if (cmd.status != MTLCommandBufferStatusCompleted)
                    check(nil, "Metal exposure failed", cmd.error);
                if (trace) triangleCount = count/3;
                return;
            }
        }
        if (scaler) {
            scaler.colorTexture = result;
            [scaler encodeToCommandBuffer:cmd];
            result = scaled;
        }
        if (highlights && view[20*4]>0.f) {
            auto bright = [cmd computeCommandEncoder];
            check(bright, "Could not encode highlight separation");
            [bright setComputePipelineState:highlights];
            [bright setTexture:result atIndex:0];
            [bright setTexture:glow atIndex:1];
            [bright dispatchThreads:MTLSizeMake(glow.width,glow.height,1) threadsPerThreadgroup:MTLSizeMake(16,16,1)];
            [bright endEncoding];
            auto blur = [cmd blitCommandEncoder];
            check(blur, "Could not encode highlight pyramid");
            [blur generateMipmapsForTexture:glow];
            [blur endEncoding];
        }
        auto compute = [cmd computeCommandEncoder];
        check(compute, "Could not encode RGB output");
        [compute setComputePipelineState:pack];
        [compute setTexture:result atIndex:0];
        [compute setTexture:glow ?: dummy atIndex:1];
        float finalView[viewBytes / sizeof(float)];
        std::memcpy(finalView, view, viewBytes);
        finalView[17*4] = float(outWidth);
        finalView[17*4+1] = float(outHeight);
        finalView[16*4+3] = view[20*4+2]; // POST runs once at the nominal timestamp.
        [compute setBytes:finalView length:viewBytes atIndex:1];
        [compute setBuffer:readback offset:0 atIndex:0];
        const NSUInteger block = flags & PQ ? 2 : 1;
        [compute dispatchThreads:MTLSizeMake(outWidth/block, outHeight/block, 1)
           threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [compute endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted)
            check(nil, "Core Metal command failed", cmd.error);
        if (trace) triangleCount = count/3;
        std::memcpy(rgb, readback.contents, outWidth * outHeight * 3);
    }
};

} // namespace

extern "C" void *ashen_core_create(unsigned w, unsigned h, unsigned shadow, unsigned samples,
                                   const char *source, char *name, size_t length,
                                   unsigned ow, unsigned oh, unsigned options) {
    @autoreleasepool {
        try {
            auto renderer = std::make_unique<CoreRenderer>(w, h, shadow, samples, source, ow, oh, options);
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

extern "C" unsigned ashen_core_features(char *name, size_t capacity) {
    @autoreleasepool {
        auto device = MTLCreateSystemDefaultDevice();
        if (!device) return 0;
        std::snprintf(name, capacity, "%s", device.name.UTF8String);
        NSDictionary *spec = @{
            (__bridge NSString *)kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder: @YES
        };
        CFDictionaryRef props = nullptr;
        OSStatus status = VTCopySupportedPropertyDictionaryForEncoder(
            1920, 1080, kCMVideoCodecType_HEVC, (__bridge CFDictionaryRef)spec, nullptr, &props);
        if (props) CFRelease(props);
        return (device.supportsRaytracingFromRender ? 1u : 0u) |
               ([MTLFXSpatialScalerDescriptor supportsDevice:device] ? 2u : 0u) |
               (status == noErr ? 4u : 0u);
    }
}

extern "C" void ashen_core_stats(void *handle, unsigned *stats) {
    auto core = static_cast<CoreRenderer *>(handle);
    stats[0] = core->builds;
    stats[1] = core->tracedFrames;
}
