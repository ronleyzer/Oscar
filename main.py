from preprocessing import PreProcessingData



if __name__ == '__main__':
    processor = PreProcessingData("input_data")
    csv_dict = processor.read_all_csvs()

    print("HY!")





