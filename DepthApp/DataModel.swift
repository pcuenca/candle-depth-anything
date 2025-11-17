import CoreImage
import SwiftUI
import os

import CandleDepth

// Using 512x512 for now because 518x518 creates a non-contiguous CVPixelBuffer
fileprivate let targetSize = CGSize(width: 512, height: 512)

final class DataModel: ObservableObject {
    let camera = Camera()
    let context = CIContext()

    /// A pixel buffer used as input to the model.
    let inputPixelBuffer: CVPixelBuffer

    /// The last image captured from the camera.
    var lastImage = OSAllocatedUnfairLock<CIImage?>(uncheckedState: nil)

    lazy var candleInputImage = makeDepthInput(from: inputPixelBuffer)

    var candleOutputImage = CandleDepthImage()

    /// The resulting depth image.
    @Published var depthImage: Image?
    
    init() {
        // Create a reusable buffer to avoid allocating memory for every model invocation
        var buffer: CVPixelBuffer!
        let status = CVPixelBufferCreate(
            kCFAllocatorDefault,
            Int(targetSize.width),
            Int(targetSize.height),
            kCVPixelFormatType_32BGRA,  // We probably need 32RGBA for candle compatibility, but it's not compatible with CVPixelBuffer on ioS
            nil,
            &buffer
        )
        guard status == kCVReturnSuccess else {
            fatalError("Failed to create pixel buffer")
        }

        // Verify the buffer is contiguous so we can reuse in Candle without copying
        assert(CVPixelBufferGetBytesPerRow(buffer!) == Int(4 * targetSize.width), "Pixel buffer must be contiguous")

        inputPixelBuffer = buffer

        // Decouple running the model from the camera feed since the model will run slower
        Task.detached(priority: .userInitiated) {
            await self.runModel()
        }
        Task {
            await handleCameraFeed()
        }
    }
    
    func handleCameraFeed() async {
        let imageStream = camera.previewStream
        for await image in imageStream {
            lastImage.withLock({ $0 = image })
        }
    }

    func runModel() async {
        try! await loadCandleModel()

        let clock = ContinuousClock()
        var durations = [ContinuousClock.Duration]()

        while !Task.isCancelled {
            let image = lastImage.withLock({ $0 })
            if let pixelBuffer = image?.pixelBuffer {
                let duration = await clock.measure {
                    try? await performInference(pixelBuffer)
                }
                durations.append(duration)
            }

            let measureInterval = 10
            if durations.count == measureInterval {
                let total = durations.reduce(Duration(secondsComponent: 0, attosecondsComponent: 0), +)
                let average = total / measureInterval
                print("Average model runtime: \(average.formatted(.units(allowed: [.milliseconds])))")
                durations.removeAll(keepingCapacity: true)
            }

            // Slow down inference to prevent freezing the UI
            try? await Task.sleep(for: .milliseconds(10))
        }
    }

    func performInference(_ pixelBuffer: CVPixelBuffer) async throws {
        // Resize the input frame
        let originalSize = CGSize(width: CVPixelBufferGetWidth(pixelBuffer), height: CVPixelBufferGetHeight(pixelBuffer))
        let inputImage = CIImage(cvPixelBuffer: pixelBuffer).resized(to: targetSize)

        context.render(inputImage, to: inputPixelBuffer)

        guard let candleInputImage = candleInputImage else {
            throw DepthError("Could not render image as CandleDepthImageView")
        }

        // TODO: reuse the output image memory and the candleRequest
        var candleRequest = CandleDepthRequest(image: candleInputImage, use_color_map: 0)
        let status = candle_depth_infer(&candleRequest, &candleOutputImage)
        guard status == Ok else {
            let lastError = String(cString: candle_depth_last_error())
            throw DepthError("Candle depth inference error: \(lastError)")
        }

        guard let cgImage = makeCGImage(from: &candleOutputImage) else {
            throw DepthError("Could not represent result as CGImage")
        }
        candle_depth_free_image(&candleOutputImage)

        let outputImage = CIImage(cgImage: cgImage)
            .resized(to: originalSize)
            .image

//        let outputImage = CIImage(cvPixelBuffer: result.depth)
//            .resized(to: originalSize)
//            .image

        Task { @MainActor in
            depthImage = outputImage
        }
    }
}

fileprivate extension CIImage {
    var image: Image? {
        let ciContext = CIContext()
        guard let cgImage = ciContext.createCGImage(self, from: self.extent) else { return nil }
        return Image(decorative: cgImage, scale: 1, orientation: .up)
    }
}
