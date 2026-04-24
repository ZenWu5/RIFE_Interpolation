import unittest

from inter_src.cli import build_arg_parser
from inter_src.backend.model_loader import checkpoint_path
from inter_src.io.ffmpeg_io import FFmpegVideoIO


class CLITests(unittest.TestCase):
    def test_removed_arguments_are_not_available(self) -> None:
        parser = build_arg_parser()

        with self.assertRaises(SystemExit):
            parser.parse_args(
                [
                    "--input",
                    "in.mp4",
                    "--output",
                    "out.mp4",
                    "--rife-scale",
                    "1.0",
                ]
            )

        with self.assertRaises(SystemExit):
            parser.parse_args(
                [
                    "--input",
                    "in.mp4",
                    "--output",
                    "out.mp4",
                    "--black-threshold",
                    "10",
                ]
            )

    def test_parser_supports_new_runtime_controls(self) -> None:
        parser = build_arg_parser()
        args = parser.parse_args(
            [
                "--input",
                "in.mp4",
                "--output",
                "out.mp4",
                "--precision",
                "bf16",
                "--gpu-parallel-mode",
                "auto",
                "--workers",
                "2",
            ]
        )

        self.assertEqual(args.precision, "bf16")
        self.assertEqual(args.gpu_parallel_mode, "auto")
        self.assertEqual(args.workers, 2)

    def test_gpu_parallel_defaults_to_parallel(self) -> None:
        parser = build_arg_parser()
        args = parser.parse_args(["--input", "in.mp4", "--output", "out.mp4"])

        self.assertEqual(args.gpu_parallel_mode, "parallel")

    def test_removed_output_selection_arguments_are_not_available(self) -> None:
        parser = build_arg_parser()

        with self.assertRaises(SystemExit):
            parser.parse_args(
                [
                    "--input",
                    "in.mp4",
                    "--output",
                    "out.mp4",
                    "--io-backend",
                    "ffmpeg",
                ]
            )

        with self.assertRaises(SystemExit):
            parser.parse_args(
                [
                    "--input",
                    "in.mp4",
                    "--output",
                    "out.mp4",
                    "--codec",
                    "mp4v",
                ]
            )

    def test_model_checkpoint_path_is_fixed_to_inter_src(self) -> None:
        path = checkpoint_path()

        self.assertEqual(path.parent.name, "inter_src")
        self.assertEqual(path.name, "flownet.pkl")

    def test_ffmpeg_writer_is_hardwired_to_x264(self) -> None:
        self.assertEqual(FFmpegVideoIO.VIDEO_CODEC, "libx264rgb")
        self.assertEqual(FFmpegVideoIO.PIX_FMT, "rgb24")


if __name__ == "__main__":
    unittest.main()
