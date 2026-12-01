from src.download_urfd import DatasetLinkParser


def test_dataset_link_parser_accepts_only_official_class_cam0_mp4_links():
    parser = DatasetLinkParser()
    parser.feed(
        """
        <a href="./data/fall-01-cam0.mp4">fall</a>
        <a href="./data/adl-40-cam0.mp4">activity</a>
        <a href="./data/fall-01-cam1.mp4">alternate view</a>
        <a href="https://example.com/fall-02-cam0.mp4">external</a>
        <a href="./data/fall-03-cam0.zip">archive</a>
        """
    )

    assert parser.video_links == {"fall-01-cam0.mp4", "adl-40-cam0.mp4"}
