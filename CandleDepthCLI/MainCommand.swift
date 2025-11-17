import ArgumentParser
import CoreImage
import ImageIO
import UniformTypeIdentifiers

import CandleDepth

// The candle DINOv2 implementation seems to expect square images
let targetSize = CGSize(width: 518, height: 518)
let context = CIContext()

@main
struct MainCommand: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "depth",
        abstract: "Performs depth estimation on an image."
    )

    @Option(name: .shortAndLong, help: "The input image file.")
    var input: String

    @Option(name: .shortAndLong, help: "The output image file.")
    var output: String

    mutating func run() async throws {
        // Load model
        try await loadCandleModel()

        // Load the input image
        guard let inputImage = CIImage(contentsOf: URL(filePath: input)) else {
            print("Failed to load image.")
            throw ExitCode(EXIT_FAILURE)
        }
        print("Original image size \(inputImage.extent)")

        let resizedImage = inputImage.resized(to: targetSize)

        // TODO: in a video app, we would want to use the CVPixelBuffer memory directly

        // Render to CandleDepthImageView
        guard let (data, candleInputImage) = makeDepthInput(from: resizedImage, context: context) else {
            throw DepthError("Could not render image as CandleDepthImageView")
        }

        var candleOutputImage = CandleDepthImage()

        // Run inference
        let clock = ContinuousClock()
        let start = clock.now
        var candleRequest = CandleDepthRequest(image: candleInputImage, use_color_map: 0)
        let status = candle_depth_infer(&candleRequest, &candleOutputImage)
        guard status == Ok else {
            let lastError = String(cString: candle_depth_last_error())
            throw DepthError("Candle depth inference error: \(lastError)")
        }
        var duration = clock.now - start
        print("Model inference took \(duration.formatted(.units(allowed: [.seconds, .milliseconds])))")

        // Run a second inference after warmup
        let status2 = candle_depth_infer(&candleRequest, &candleOutputImage)
        guard status2 == Ok else {
            let lastError = String(cString: candle_depth_last_error())
            throw DepthError("Candle depth inference error: \(lastError)")
        }
        duration = clock.now - start - duration
        print("Second inference took \(duration.formatted(.units(allowed: [.seconds, .milliseconds])))")

        // TODO: In a real app we could maybe use a pixel buffer instead. Candle could ideally write into the pixel buffer memory.
        guard let cgImage = makeCGImage(from: &candleOutputImage) else {
            throw DepthError("Could not represent result as CGImage")
        }
        // We would keep it around in an iterative app
        candle_depth_free_image(&candleOutputImage)

        // Undo the scale to match the original image size
        var outputImage = CIImage(cgImage: cgImage)
//        outputImage = outputImage.resized(to: CGSize(width: inputImage.extent.width, height: inputImage.extent.height))

        // Save the depth image
        context.writePNG(outputImage, to: URL(filePath: output))
    }
}
